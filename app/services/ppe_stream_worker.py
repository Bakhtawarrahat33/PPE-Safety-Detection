"""
PPE Stream Worker
-----------------
Per-camera thread that runs the EXACT detection logic from
run_cameras_with_face_tracking.py. ViolationState and ActiveRecording
are copied verbatim from that file so behaviour is identical.

Annotated frames are pushed to frame_store for the MJPEG stream endpoint.
"""

import sys
import os
import threading
import time
import logging
import math
import json
import cv2
import numpy as np
import requests
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)

# ── Project root ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from .frame_store import set_frame

# ── Registry ─────────────────────────────────────────────────────────────────
# _registered  : camera IDs that have an active PPEStreamThread
#                 (set when thread starts, cleared when it stops)
# _active_threads: camera_id -> PPEStreamThread object
_registered     = set()          # <── used by worker.py guard
_active_threads = {}
_registry_lock  = threading.Lock()

# ── Shared YOLO model singleton ───────────────────────────────────────────────
_model_lock   = threading.Lock()
_models       = {}
_USE_GPU      = False
_helmet_ids   = []
_vest_ids     = []

# Constants — verbatim from run_cameras_with_face_tracking.py
BASE_CONF          = 0.45           # Raised: filters small/low-conf PPE detections
CAM_SIZE           = (640, 360)
INFERENCE_IMGSZ    = 640
IOU_THRESHOLD      = 0.45
USE_FP16           = False
VIOLATION_THRESHOLD = 10.0           # seconds
API_ALERT_URL      = "http://localhost:8001/api/ppe-alert"
EVIDENCE_DIR       = os.path.join(BASE_DIR, "evidence")
FACE_DB_PATH       = os.path.join(BASE_DIR, "face_database.pkl")
FACE_SIMILARITY_THRESHOLD = 0.3
PERSON_MIN_AREA    = 6000           # Raised: ignores small object/clothing detections
FALL_ALERT_SECONDS = 5.0
os.makedirs(EVIDENCE_DIR, exist_ok=True)

SKIP_VEST_CLASSES = {
    'gloves','boots','goggles','none','Person',
    'no_helmet','no_goggle','no_gloves','no_boots',
    'no-helmet','no-gloves','no-boots','no-goggle'
}


# ─────────────────────────────────────────────────────────────────────────────
# ViolationState — copied verbatim from run_cameras_with_face_tracking.py
# ─────────────────────────────────────────────────────────────────────────────
class ViolationState:
    """Tracks violation duration for a specific person to prevent flickers/duplicates"""
    def __init__(self, person_id):
        self.person_id = person_id
        self.violation_starts = {}
        self.active_violations = set()
        self.last_alert_time = 0

    def reset_cooldowns(self):
        self.last_alert_time = 0
        self.active_violations.clear()

    def update(self, current_violations):
        alerts = []
        now = datetime.now()
        timestamp = now.timestamp()
        newly_confirmed = []

        for v in current_violations:
            if v not in self.violation_starts:
                self.violation_starts[v] = now
            threshold = 0.5 if v == "RESTRICTED_AREA_INTRUSION" else VIOLATION_THRESHOLD
            duration = (now - self.violation_starts[v]).total_seconds()
            if duration >= threshold:
                if v not in self.active_violations:
                    newly_confirmed.append(v)
                    self.active_violations.add(v)

        if newly_confirmed:
            is_high_priority = "RESTRICTED_AREA_INTRUSION" in newly_confirmed
            if is_high_priority or (timestamp - self.last_alert_time) >= 600:
                if not is_high_priority:
                    self.last_alert_time = timestamp
                merged = " + ".join(sorted(newly_confirmed))
                alerts.append(merged)
            else:
                logger.debug("[Cooldown] Suppressing alerts for %s: %s", self.person_id, newly_confirmed)

        for v in list(self.violation_starts.keys()):
            if v not in current_violations:
                del self.violation_starts[v]
                self.active_violations.discard(v)

        return alerts


# ─────────────────────────────────────────────────────────────────────────────
# ActiveRecording — copied verbatim from run_cameras_with_face_tracking.py
# ─────────────────────────────────────────────────────────────────────────────
class ActiveRecording:
    """Represents an active video recording session for a violation"""
    def __init__(self, start_time, pre_frames, camera_id, person_id, violation_type, track_id):
        self.start_time     = start_time
        self.frames         = list(pre_frames)[-75:]
        self.camera_id      = camera_id
        self.person_id      = person_id
        self.violation_type = violation_type
        self.track_id       = track_id
        self.done           = False

    def add_frame(self, frame):
        if self.done: return
        self.frames.append(frame)
        if (datetime.now() - self.start_time).total_seconds() >= 3.0:
            self.done = True
            self.save_and_alert()

    def save_and_alert(self):
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            timestamp_str = int(datetime.now().timestamp())
            filename  = f"violation_{self.track_id}_{self.violation_type}_{timestamp_str}.webm"
            filepath  = os.path.join(EVIDENCE_DIR, filename)
            if not self.frames:
                return
            h, w, _ = self.frames[0].shape
            out = cv2.VideoWriter(filepath, cv2.VideoWriter_fourcc(*'VP80'), 30.0, (w, h))
            for f in self.frames:
                out.write(f)
            out.release()
            logger.info("[Evidence] Saved %s", filepath)
            video_link = f"http://localhost:8001/evidence/{filename}"
            payload = {
                "track_id":       int(self.track_id) if isinstance(self.track_id, (int, float)) else 0,
                "person_id":      str(self.person_id),
                "timestamp":      datetime.now().isoformat(),
                "camera_id":      str(self.camera_id),
                "violation_type": self.violation_type,
                "video_link":     video_link,
                "screenshot_path": ""
            }
            resp = requests.post(API_ALERT_URL, json=payload, timeout=5)
            if resp.status_code == 200:
                logger.info("[Alert] Sent: %s", self.violation_type)
            else:
                logger.warning("[Alert] API %s: %s", resp.status_code, resp.text)
        except Exception:
            logger.exception("[ActiveRecording] _worker error")


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (lazy, singleton)
# ─────────────────────────────────────────────────────────────────────────────
def _ensure_models():
    global _USE_GPU, _helmet_ids, _vest_ids
    with _model_lock:
        if _models:
            return
        import torch
        from ultralytics import YOLO

        _USE_GPU  = torch.cuda.is_available()
        device    = 0 if _USE_GPU else "cpu"
        weights   = os.path.join(BASE_DIR, "Weights")

        logger.info("[PPEStreamWorker] Loading models…  GPU=%s", _USE_GPU)
        mdl_h = YOLO(os.path.join(weights, "helmet.pt"))
        mdl_v = YOLO(os.path.join(weights, "yolov8_vest_small.pt"))
        mdl_p = YOLO(os.path.join(weights, "yolov8n-pose.pt"))
        mdl_o = YOLO(os.path.join(weights, "yolov8n.pt"))

        if _USE_GPU:
            mdl_h = mdl_h.to("cuda:0")
            mdl_v = mdl_v.to("cuda:0")
            mdl_p = mdl_p.to("cuda:0")
            mdl_o = mdl_o.to("cuda:0")

        _helmet_ids = [i for i,n in mdl_h.names.items()
                       if n in {"Hardhat","NO-Hardhat","head","helmet","hi-viz helmet"}]
        _vest_ids   = list(mdl_v.names.keys())

        _models.update({
            "person": mdl_p, "helmet": mdl_h,
            "vest":   mdl_v, "object": mdl_o,
            "hazard_ids": [i for i,n in mdl_o.names.items()
                           if n in {"wrench","hammer","screwdriver","bottle","vase","cup","scissors","knife"}]
        })
        logger.info("[PPEStreamWorker] Models ready  GPU=%s  helmet_ids=%s", _USE_GPU, _helmet_ids)


# ─────────────────────────────────────────────────────────────────────────────
# Per-camera thread
# ─────────────────────────────────────────────────────────────────────────────
class PPEStreamThread(threading.Thread):
    def __init__(self, camera_id, source, fps=15, is_entrance=False):
        super().__init__(daemon=True, name=f"PPEStream-{camera_id}")
        self.camera_id   = camera_id
        self.source      = source
        self.fps         = fps
        self.is_entrance = is_entrance
        self._stop_evt   = threading.Event()

    def stop(self):
        self._stop_evt.set()

    def _open_cap(self):
        src = self.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        if isinstance(src, int):
            cap = (cv2.VideoCapture(src, cv2.CAP_DSHOW)
                   if os.name == "nt" else cv2.VideoCapture(src))
        elif isinstance(src, str) and src.startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(str(src))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        camera_id   = self.camera_id
        is_entrance = self.is_entrance
        cam_idx     = 0

        try:
            # ── Load models (blocks until done) ─────────────────────────────
            _ensure_models()
        except Exception:
            logger.exception("[PPEStreamThread] Model load failed for %s", camera_id)
            with _registry_lock:
                _registered.discard(camera_id)
            return

        model_person = _models["person"]
        model_helmet = _models["helmet"]
        model_vest   = _models["vest"]
        device_arg   = 0 if _USE_GPU else "cpu"

        # ── Managers (optional, graceful failures) ────────────────────────
        central_manager = None
        try:
            from central_tracking_manager import CentralTrackingManager
            import central_tracking_manager as _ctm
            if not hasattr(_ctm, "_singleton"):
                _ctm._singleton = CentralTrackingManager()
            central_manager = _ctm._singleton
        except Exception as ex:
            logger.warning("[PPEStreamThread] CentralTrackingManager unavailable: %s", ex)

        face_manager = None
        if is_entrance:
            try:
                from face_recognition_manager import FaceRecognitionManager
                face_manager = FaceRecognitionManager(
                    face_db_path=FACE_DB_PATH,
                    similarity_threshold=FACE_SIMILARITY_THRESHOLD
                )
            except Exception as ex:
                logger.warning("[PPEStreamThread] FaceRecognitionManager unavailable: %s", ex)

        # ── Per-camera state ──────────────────────────────────────────────
        tracker_person_map   = {}
        tracker_coasting     = {}
        violation_states     = {}
        active_recordings    = []
        last_ppe_detections  = {}
        object_history       = {camera_id: {}}
        frame_counters       = {camera_id: 0}
        frame_buffer         = deque(maxlen=75)

        # ── Open camera ───────────────────────────────────────────────────
        cap = self._open_cap()
        if not cap.isOpened():
            logger.error("[PPEStreamThread] Cannot open %s", self.source)
            with _registry_lock:
                _registered.discard(camera_id)
            return

        interval = 1.0 / max(1, self.fps)
        logger.info("[PPEStreamThread] ▶ camera=%s  entrance=%s  GPU=%s", camera_id, is_entrance, _USE_GPU)

        # ═══════════════════════════════════════════════════════════════════
        # MAIN LOOP — mirrors run_cameras_with_face_tracking.py exactly
        # ═══════════════════════════════════════════════════════════════════
        while not self._stop_evt.is_set():
            t0 = time.time()

            ret, frame = cap.read()
            if not ret:
                logger.warning("[PPEStreamThread] Read failed for %s, retrying…", camera_id)
                time.sleep(0.5)
                cap.release()
                cap = self._open_cap()
                continue

            frame = cv2.resize(frame, CAM_SIZE)
            frame_buffer.append(frame.copy())
            current_time = time.time()

            # "Active" green dot (line 560 in source)
            cv2.circle(frame, (30, 30), 10, (0, 255, 0), -1)

            tracked_persons    = {}
            all_detections     = []
            current_frame_tids = set()
            trackers_with_faces = set()

            if camera_id not in object_history:
                object_history[camera_id] = {}
            frame_counters[camera_id] = frame_counters.get(camera_id, 0) + 1

            # ── 1. PERSON DETECTION ─────────────────────────────────────────
            # Exact call: lines 586-599 of run_cameras_with_face_tracking.py
            try:
                res_person = model_person.track(
                    frame,
                    conf=0.55,          # Raised from 0.3 — prevents clothes/objects being detected as persons
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    imgsz=INFERENCE_IMGSZ,
                    verbose=False,
                    iou=IOU_THRESHOLD,
                    half=USE_FP16,
                    device=device_arg,
                    max_det=10,
                    agnostic_nms=True,
                )
                if res_person and len(res_person) > 0:
                    result = res_person[0]
                    if result.boxes.id is not None:
                        boxes      = result.boxes.xyxy.cpu().numpy()
                        ids        = result.boxes.id.cpu().numpy().astype(int)
                        kpts_array = (result.keypoints.xy.cpu().numpy()
                                      if result.keypoints is not None
                                      else [None]*len(boxes))
                        for b, tid, kp in zip(boxes, ids, kpts_array):
                            x1,y1,x2,y2 = b
                            w_ = x2-x1; h_ = y2-y1
                            if w_*h_ < PERSON_MIN_AREA: continue
                            ar = h_/w_ if w_ > 0 else 0
                            if ar < 0.2 or ar > 5.0: continue
                            current_frame_tids.add(tid)

                            # Fall detection (exact copy)
                            is_fallen = False; angle = 0.0
                            if kp is not None and len(kp) >= 13:
                                ls,rs = kp[5],kp[6]; lh,rh = kp[11],kp[12]
                                if all(v[0]>0 and v[1]>0 for v in [ls,rs,lh,rh]):
                                    msh = ((ls[0]+rs[0])/2,(ls[1]+rs[1])/2)
                                    mhp = ((lh[0]+rh[0])/2,(lh[1]+rh[1])/2)
                                    dx = mhp[0]-msh[0]; dy = mhp[1]-msh[1]
                                    angle = math.degrees(math.atan2(abs(dx),abs(dy)+1e-6))
                                    is_fallen = angle > 45.0
                                    cv2.line(frame,(int(msh[0]),int(msh[1])),(int(mhp[0]),int(mhp[1])),(0,255,255),3)
                                    cv2.circle(frame,(int(msh[0]),int(msh[1])),5,(255,0,0),-1)
                                    cv2.circle(frame,(int(mhp[0]),int(mhp[1])),5,(0,0,255),-1)

                            state_str = "Fallen" if is_fallen else "Upright"
                            color     = (0,0,255) if is_fallen else (0,255,0)
                            if tid not in object_history[camera_id]:
                                object_history[camera_id][tid] = {
                                    'state':'Upright','fall_start_time':None,
                                    'last_seen_time':current_time,'last_bbox':[x1,y1,x2,y2],'fall_alerted':False
                                }
                            ts_s = object_history[camera_id][tid]
                            ts_s['state'] = state_str; ts_s['last_seen_time'] = current_time
                            ts_s['last_bbox'] = [int(x1),int(y1),int(x2),int(y2)]
                            if is_fallen:
                                if ts_s['fall_start_time'] is None: ts_s['fall_start_time'] = current_time
                                tf = current_time - ts_s['fall_start_time']
                                cv2.putText(frame,f"Falling: {tf:.1f}s",(int(x1),int(y1)-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
                                if tf >= FALL_ALERT_SECONDS and not ts_s.get('fall_alerted'):
                                    pid_v = tracker_person_map.get((cam_idx,tid),"Unknown")
                                    active_recordings.append(ActiveRecording(
                                        datetime.now(),frame_buffer,camera_id,pid_v,"FALLING",int(tid)))
                                    ts_s['fall_alerted'] = True
                            else:
                                ts_s['fall_start_time'] = None; ts_s['fall_alerted'] = False
                                cv2.putText(frame,f"State: {state_str}",(int(x1),int(y1)-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

                            cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),color,2)
                            tracked_persons[tid] = b
            except Exception:
                logger.exception("[PPEStreamThread] Person detection error")

            # ── 2. PPE DETECTION ─────────────────────────────────────────────
            # Exact pattern: lines 702-749
            try:
                res_h = model_helmet.track(
                    frame, conf=BASE_CONF, persist=True, classes=_helmet_ids,
                    imgsz=INFERENCE_IMGSZ, verbose=False, iou=IOU_THRESHOLD,
                    half=USE_FP16, device=device_arg)
                res_v = model_vest.track(
                    frame, conf=BASE_CONF, persist=True, classes=_vest_ids,
                    imgsz=INFERENCE_IMGSZ, verbose=False, iou=IOU_THRESHOLD,
                    half=USE_FP16, device=device_arg)

                for res, model in [(res_h, model_helmet), (res_v, model_vest)]:
                    if not res or len(res) == 0: continue
                    result = res[0]
                    if result.boxes.id is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        rids  = result.boxes.id.cpu().numpy().astype(int)
                        clss  = result.boxes.cls.cpu().numpy().astype(int)
                        confs = result.boxes.conf.cpu().numpy()
                        for b2,tid2,c2,cf2 in zip(boxes,rids,clss,confs):
                            cn = model.names[c2]
                            if cn in ('helmet','hi-viz helmet'): cn = 'Hardhat'
                            elif cn == 'head':                    cn = 'NO-Hardhat'
                            elif cn == 'vest':                    cn = 'Safety Vest'
                            elif cn in SKIP_VEST_CLASSES:         continue
                            all_detections.append((b2,tid2,cn,cf2))
                    elif result.boxes.xyxy is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        clss  = result.boxes.cls.cpu().numpy().astype(int)
                        confs = result.boxes.conf.cpu().numpy()
                        for b2,c2,cf2 in zip(boxes,clss,confs):
                            cn = model.names[c2]
                            if cn in ('helmet','hi-viz helmet'): cn = 'Hardhat'
                            elif cn == 'head':                    cn = 'NO-Hardhat'
                            elif cn == 'vest':                    cn = 'Safety Vest'
                            elif cn in SKIP_VEST_CLASSES:         continue
                            all_detections.append((b2,-1,cn,cf2))
            except Exception:
                logger.exception("[PPEStreamThread] PPE detection error")

            # ── 3. Proxy person creation ─────────────────────────────────────
            for pb2,pt2,pc2,_ in list(all_detections):
                pid_px = (10000+pt2) if pt2!=-1 else (10000+hash((cam_idx,tuple(pb2),pc2))%10000)
                pcx = (pb2[0]+pb2[2])/2; pcy = (pb2[1]+pb2[3])/2
                inside = any(tb[0]<pcx<tb[2] and tb[1]<pcy<tb[3] for tb in tracked_persons.values())
                if not inside:
                    pw2=pb2[2]-pb2[0]; ph2=pb2[3]-pb2[1]
                    if 'Vest' in pc2:
                        prox=[pb2[0],max(0,pb2[1]-ph2*0.3),pb2[2],min(CAM_SIZE[1],pb2[3]+ph2*1.5)]
                    else:
                        prox=[max(0,pb2[0]-pw2*0.5),pb2[1],min(CAM_SIZE[0],pb2[2]+pw2*0.5),min(CAM_SIZE[1],pb2[3]+ph2*4.0)]
                    tracked_persons[pid_px] = np.array(prox)

            # ── 4. Coasting ────────────────────────────────────────────────
            for k,data in list(tracker_coasting.items()):
                if k[0]!=cam_idx: continue
                tid2=k[1]
                if tid2 not in tracked_persons:
                    p2=data.get('person_id')
                    # KEY FIX: Unknown/unidentified persons get 0.1s coast (near-instant removal)
                    # Named persons get 1.0s coast to handle brief occlusion
                    timeout=1.0 if (p2 and not str(p2).startswith('U') and p2!='???') else 0.1
                    if current_time-data['last_seen']<timeout:
                        tracked_persons[tid2]=data['bbox']
                        if data['person_id'] and (cam_idx,tid2) not in tracker_person_map:
                            tracker_person_map[(cam_idx,tid2)]=data['person_id']

            # ── 5. Face recognition ────────────────────────────────────────
            if is_entrance and face_manager:
                try:
                    for fr in face_manager.process_frame_for_faces(frame):
                        pid_f=fr['person_id']; fbox=fr['bbox']; sim=fr['similarity']; auth=fr['authorized']
                        best_tid2=None; best_dist=float('inf')
                        if not tracked_persons and pid_f:
                            fx1,fy1,fx2,fy2=fbox; fh2=fy2-fy1; fw2=fx2-fx1
                            prx=np.array([max(0,fx1-fw2*0.2),fy1,min(CAM_SIZE[0],fx2+fw2*0.2),min(CAM_SIZE[1],fy2+fh2*5.0)])
                            prx_id=50000+hash(tuple(fbox))%1000
                            tracked_persons[prx_id]=prx; best_tid2=prx_id; best_dist=0
                        else:
                            fcx=(fbox[0]+fbox[2])/2; fcy=(fbox[1]+fbox[3])/2
                            for t_id2,pb2 in tracked_persons.items():
                                pcx=(pb2[0]+pb2[2])/2; pcy=(pb2[1]+pb2[3])/2
                                d=np.sqrt((fcx-pcx)**2+(fcy-pcy)**2)
                                if d<best_dist: best_dist=d; best_tid2=t_id2

                        if best_tid2 is not None and best_dist<500:
                            if auth and pid_f:
                                if central_manager:
                                    central_manager.register_person(pid_f,best_tid2,camera_id,None,tracked_persons[best_tid2])
                                tracker_person_map[(cam_idx,best_tid2)]=pid_f
                                trackers_with_faces.add(best_tid2)
                            else:
                                existing=tracker_person_map.get((cam_idx,best_tid2))
                                if existing and not str(existing).startswith('U'):
                                    trackers_with_faces.add(best_tid2)
                                else:
                                    up_id=(central_manager.register_unauthorized_person(best_tid2,camera_id,tracked_persons.get(best_tid2))
                                           if central_manager else f"U{best_tid2}")
                                    tracker_person_map[(cam_idx,best_tid2)]=up_id
                                    trackers_with_faces.add(best_tid2)

                        fx1,fy1,fx2,fy2=fbox; fc=(0,255,0) if auth else (0,0,255)
                        cv2.rectangle(frame,(fx1,fy1),(fx2,fy2),fc,2)
                        lbl=f"Person {pid_f} ({sim:.2f})" if auth else f"Unknown ({sim:.2f})"
                        (lw2,lh2),_=cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
                        cv2.rectangle(frame,(fx1,fy1-lh2-10),(fx1+lw2,fy1),fc,-1)
                        cv2.putText(frame,lbl,(fx1,fy1-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
                except Exception:
                    logger.exception("[PPEStreamThread] Face recognition error")

            # ── 6. Person ID assignment ────────────────────────────────────
            for tid2 in list(tracked_persons.keys()):
                pid2=tracker_person_map.get((cam_idx,tid2))
                if not pid2 or pid2=='???':
                    if central_manager:
                        pid2=(central_manager.get_person_by_tracker(tid2,camera_id) or
                              central_manager.identify_new_tracker(tid2,camera_id,tracked_persons[tid2]))
                    tracker_person_map[(cam_idx,tid2)]=pid2 if pid2 else '???'

            # ── 7. Update coasting cache ──────────────────────────────────
            for tid2,bbox2 in tracked_persons.items():
                tracker_coasting[(cam_idx,tid2)]={
                    'bbox':bbox2,'person_id':tracker_person_map.get((cam_idx,tid2)),'last_seen':current_time
                }

            # ── 8. Violation logic ────────────────────────────────────────
            person_ppe_map={}
            for (box2,tr_tid,cn,_) in all_detections:
                owner=None
                if tr_tid!=-1: owner=tracker_person_map.get((cam_idx,tr_tid))
                if not owner:
                    cx2=(box2[0]+box2[2])/2; cy2=(box2[1]+box2[3])/2
                    for t2,pb2 in tracked_persons.items():
                        if pb2[0]<cx2<pb2[2] and pb2[1]<cy2<pb2[3]:
                            owner=tracker_person_map.get((cam_idx,t2)); break
                if not owner or owner=='???':
                    m_tid=tr_tid if tr_tid!=-1 else None
                    if not m_tid:
                        cx2=(box2[0]+box2[2])/2; cy2=(box2[1]+box2[3])/2
                        for t2,pb2 in tracked_persons.items():
                            if pb2[0]<cx2<pb2[2] and pb2[1]<cy2<pb2[3]: m_tid=t2; break
                    if m_tid is None: continue
                    owner=f"Unknown_T{m_tid}"
                person_ppe_map.setdefault(owner,set()).add(cn)

            # Conflict resolution (positive overrides negative)
            current_frame_violations={}
            person_has_positive={}
            for pid_v,items in person_ppe_map.items():
                if 'Safety Vest' in items: items.discard('NO-Safety Vest')
                if 'Hardhat'     in items: items.discard('NO-Hardhat')
                violations=[x for x in items if 'NO-' in x]
                if violations: current_frame_violations[pid_v]=violations
                for item in items:
                    if item in ('Safety Vest','Hardhat'):
                        person_has_positive.setdefault(pid_v,set()).add(item)

            active_pids={tracker_person_map.get((cam_idx,t),f"Unknown_T{t}") for t in tracked_persons}
            for pid_v in active_pids:
                sk=(cam_idx,pid_v)
                if sk not in violation_states: violation_states[sk]=ViolationState(pid_v)
                new_alerts=violation_states[sk].update(list(current_frame_violations.get(pid_v,[])))
                for alert_v in new_alerts:
                    logger.warning("🚨 VIOLATION: %s — %s (%s)", pid_v, alert_v, camera_id)
                    trk_id=next((k[1] for k,v in tracker_person_map.items() if v==pid_v and k[0]==cam_idx),"unk")
                    active_recordings.append(ActiveRecording(datetime.now(),frame_buffer,camera_id,pid_v,alert_v,trk_id))

            active_recordings=[r for r in active_recordings if not r.done]
            for rec in active_recordings: rec.add_frame(frame)

            # ── 9. Draw PPE boxes ──────────────────────────────────────────
            COLORS={'Safety Vest':(0,255,0),'Hardhat':(0,255,0),
                    'NO-Safety Vest':(0,0,255),'NO-Hardhat':(0,0,255)}
            for (box2,tr_tid,cn,cf2) in all_detections:
                if cn in ('NO-Safety Vest','NO-Hardhat'):
                    owner=None
                    if tr_tid!=-1: owner=tracker_person_map.get((cam_idx,tr_tid))
                    if not owner:
                        cx2=(box2[0]+box2[2])/2; cy2=(box2[1]+box2[3])/2
                        for t2,pb2 in tracked_persons.items():
                            if pb2[0]<cx2<pb2[2] and pb2[1]<cy2<pb2[3]:
                                owner=tracker_person_map.get((cam_idx,t2)); break
                    if owner and owner in person_has_positive:
                        if cn=='NO-Safety Vest' and 'Safety Vest' in person_has_positive[owner]: continue
                        if cn=='NO-Hardhat'     and 'Hardhat'     in person_has_positive[owner]: continue
                col2=COLORS.get(cn,(255,255,0))
                x1b,y1b,x2b,y2b=map(int,box2)
                cv2.rectangle(frame,(x1b,y1b),(x2b,y2b),col2,2)
                cv2.putText(frame,f"{cn} ({cf2:.0%})",(x1b,y2b+16),cv2.FONT_HERSHEY_SIMPLEX,0.5,col2,1)

            # ── 10. No-vest torso box ─────────────────────────────────────
            for tid2,pb2 in tracked_persons.items():
                pid2=tracker_person_map.get((cam_idx,tid2))
                if not pid2: continue
                has_vest=pid2 in person_has_positive and 'Safety Vest' in person_has_positive[pid2]
                if not has_vest:
                    px1_,py1_,px2_,py2_=map(int,pb2); ph_=py2_-py1_
                    ty1=py1_+int(ph_*0.35); ty2=py1_+int(ph_*0.75)
                    cv2.rectangle(frame,(px1_,ty1),(px2_,ty2),(0,0,255),2)
                    (lw2,lh2),_=cv2.getTextSize("No Vest",cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
                    cv2.rectangle(frame,(px1_,ty1-lh2-8),(px1_+lw2+8,ty1),(0,0,200),-1)
                    cv2.putText(frame,"No Vest",(px1_+4,ty1-4),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

            # ── 11. Person ID head boxes ──────────────────────────────────
            for tid2,pb2 in tracked_persons.items():
                if tid2 in trackers_with_faces: continue
                pid2=tracker_person_map.get((cam_idx,tid2))
                if not pid2: continue
                px1_,py1_,px2_,py2_=map(int,pb2); ph_=py2_-py1_; pw_=px2_-px1_
                fh2=int(ph_*0.35); fw2=int(pw_*0.70); cx2=(px1_+px2_)//2
                fx1_=cx2-fw2//2; fx2_=cx2+fw2//2; fy1_=py1_; fy2_=py1_+fh2
                if pid2=='???':                ic,il=(0,255,255),"Unidentified"
                elif str(pid2).startswith('U'): ic,il=(0,0,255),f"Unauthorized {pid2}"
                else:                           ic,il=(0,255,0),  f"Person {pid2}"
                cv2.rectangle(frame,(fx1_,fy1_),(fx2_,fy2_),ic,3)
                (pw2,ph2),_=cv2.getTextSize(il,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
                cv2.rectangle(frame,(fx1_,fy2_+5),(fx1_+pw2+10,fy2_+ph2+15),ic,-1)
                cv2.putText(frame,il,(fx1_+5,fy2_+ph2+10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

            # ── Push annotated frame ──────────────────────────────────────
            try:
                set_frame(camera_id, frame)
            except Exception:
                logger.exception("[PPEStreamThread] set_frame error")

            elapsed = time.time()-t0
            if interval-elapsed > 0:
                time.sleep(interval-elapsed)

        cap.release()
        with _registry_lock:
            _registered.discard(camera_id)
        logger.info("[PPEStreamThread] ■ Stopped  camera=%s", camera_id)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def start_ppe_stream(camera_id: str, source, fps: int = 15, is_entrance: bool = False):
    with _registry_lock:
        if camera_id in _registered:
            t = _active_threads.get(camera_id)
            if t and t.is_alive():
                logger.info("[PPEStreamWorker] Thread already alive for %s", camera_id)
                return
        t = PPEStreamThread(camera_id=camera_id, source=source, fps=fps, is_entrance=is_entrance)
        _active_threads[camera_id] = t
        _registered.add(camera_id)      # guard set — stays even if thread crashes
    t.start()
    logger.info("[PPEStreamWorker] Launched PPEStreamThread for %s  entrance=%s", camera_id, is_entrance)


def stop_ppe_stream(camera_id: str):
    with _registry_lock:
        _registered.discard(camera_id)
        t = _active_threads.pop(camera_id, None)
    if t:
        t.stop()
        t.join(timeout=3.0)
        logger.info("[PPEStreamWorker] Stopped %s", camera_id)


def stop_all():
    with _registry_lock:
        ids = list(_active_threads.keys())
    for cid in ids:
        stop_ppe_stream(cid)
