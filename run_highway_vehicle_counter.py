"""
Highway Vehicle Counter
-----------------------
Runs YOLOv8 + ByteTrack on a video file (or RTSP), counts unique vehicles
that cross a virtual counting line, and POSTs an alert to the API dashboard
(http://localhost:8001/api/ppe-alert) every time a new vehicle is counted.

The API dashboard at http://localhost:8001/alerts will show each vehicle
passage in real-time as the count increments.

Usage:
    python run_highway_vehicle_counter.py
    python run_highway_vehicle_counter.py --source "Highway Video.mp4"
    python run_highway_vehicle_counter.py --source 0          # webcam
"""

import cv2
import torch
import requests
import argparse
import time
import os
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
VIDEO_PATH   = r"C:\Users\hashi\Downloads\PPE LAST PHASE 3\PPE-Detection\Highway Video.mp4"
MODEL_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Weights", "yolov8n.pt")
OUTPUT_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "highway_output.mp4")
API_ALERT    = "http://localhost:8001/api/ppe-alert"
CAMERA_ID    = "highway-cam"

# COCO class IDs for vehicles
VEHICLE_CLASSES = {
    2: ("Car",        (0, 255, 255)),   # Yellow
    3: ("Motorcycle", (255, 100,  0)),  # Blue
    5: ("Bus",        (255,   0, 255)), # Magenta
    7: ("Truck",      (  0, 165, 255)), # Orange
}

# Counting line: vehicles crossing this horizontal line get counted.
# Set as a fraction of frame height (0.0 = top, 1.0 = bottom).
COUNT_LINE_FRACTION = 0.55


VEHICLE_COUNT_API = "http://localhost:8001/api/vehicle-counts"
_session_start = datetime.now().isoformat()


def send_vehicle_count(class_counts: dict, source: str = CAMERA_ID):
    """POST current per-type vehicle totals to the dashboard widget endpoint."""
    payload = {
        "counts":        {k: v for k, v in class_counts.items() if v > 0},
        "session_start": _session_start,
        "source":        source,
    }
    try:
        requests.post(VEHICLE_COUNT_API, json=payload, timeout=2)
    except Exception as e:
        print(f"  ⚠️ Count update failed: {e}")



def run(source: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🤖 Loading YOLO model from {MODEL_PATH}  (device={device})")
    model = YOLO(MODEL_PATH)
    model.to(device)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Cannot open source: {source}")
        return

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    line_y = int(h * COUNT_LINE_FRACTION)

    # VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (w, h))

    print(f"🎬 Source: {source}  [{w}×{h} @ {fps:.0f}fps  frames={total_frames}]")
    print(f"📏 Counting line: y={line_y}  (fraction={COUNT_LINE_FRACTION})")
    print(f"📡 Dashboard: http://localhost:8001/alerts")
    print("Press Q to quit early.\n")

    # Tracking state
    counted_ids   = set()           # track IDs already counted
    vehicle_count = 0               # total unique vehicles crossed
    track_history = defaultdict(list)  # track_id -> list of (cx,cy) for trail

    # Per-class counts
    class_counts = {name: 0 for name, _ in VEHICLE_CLASSES.values()}

    frame_idx = 0
    t_start   = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("✅ End of video.")
            break
        frame_idx += 1

        # ── YOLO tracking ──────────────────────────────────────────────────
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=0.4,
            iou=0.5,
            verbose=False,
            device=device,
        )

        # ── Draw counting line ─────────────────────────────────────────────
        cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 3)
        cv2.putText(frame, "COUNTING LINE", (10, line_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # ── Process detections ─────────────────────────────────────────────
        if results and results[0].boxes is not None:
            boxes  = results[0].boxes
            has_id = boxes.id is not None

            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                if cls_id not in VEHICLE_CLASSES:
                    continue

                veh_name, veh_color = VEHICLE_CLASSES[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                track_id = int(boxes.id[i]) if has_id else -1

                # ── Trail drawing ─────────────────────────────────────────
                if track_id != -1:
                    track_history[track_id].append((cx, cy))
                    if len(track_history[track_id]) > 30:
                        track_history[track_id].pop(0)
                    pts = track_history[track_id]
                    for j in range(1, len(pts)):
                        alpha = j / len(pts)
                        tc = tuple(int(c * alpha) for c in veh_color)
                        cv2.line(frame, pts[j-1], pts[j], tc, 2)

                # ── Crossing detection ────────────────────────────────────
                if track_id != -1 and track_id not in counted_ids:
                    prev = track_history[track_id]
                    if len(prev) >= 2:
                        prev_cy = prev[-2][1]
                        curr_cy = prev[-1][1]
                        # Vehicle crossed the line (going in either direction)
                        if (prev_cy < line_y <= curr_cy) or (prev_cy > line_y >= curr_cy):
                            counted_ids.add(track_id)
                            vehicle_count += 1
                            class_counts[veh_name] = class_counts.get(veh_name, 0) + 1
                            print(f"🚗 Vehicle #{vehicle_count}: {veh_name}  track_id={track_id}")
                            # POST running totals to dashboard widget
                            send_vehicle_count(class_counts)

                # ── Draw bounding box + label ─────────────────────────────
                cv2.rectangle(frame, (x1, y1), (x2, y2), veh_color, 2)
                label = f"{veh_name} #{track_id} {conf:.0%}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (x1, y1 - lh - 8), (x1 + lw + 4, y1), veh_color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        # ── HUD overlay ───────────────────────────────────────────────────
        elapsed = time.time() - t_start
        proc_fps = frame_idx / elapsed if elapsed > 0 else 0
        pct      = f"{100*frame_idx/total_frames:.1f}%" if total_frames > 0 else "?"

        overlay_lines = [
            f"Vehicles Passed: {vehicle_count}",
            f"Frame: {frame_idx}/{total_frames} ({pct})",
            f"Speed: {proc_fps:.1f} fps",
        ] + [f"  {k}: {v}" for k, v in class_counts.items() if v > 0]

        panel_h = 28 + 22 * len(overlay_lines)
        cv2.rectangle(frame, (8, 8), (300, panel_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (8, 8), (300, panel_h), (255, 255, 255), 1)
        for li, txt in enumerate(overlay_lines):
            color = (0, 255, 0) if li == 0 else (200, 200, 200)
            sz    = 0.75 if li == 0 else 0.55
            cv2.putText(frame, txt, (14, 28 + 22 * li),
                        cv2.FONT_HERSHEY_SIMPLEX, sz, color, 2 if li == 0 else 1)

        out.write(frame)
        cv2.imshow("Highway Vehicle Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("🛑 Quit signal received.")
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    t_total = time.time() - t_start
    print(f"\n{'═'*50}")
    print(f"✅ Done.  Total vehicles counted: {vehicle_count}")
    for k, v in class_counts.items():
        if v: print(f"   {k}: {v}")
    print(f"⏱  Processed {frame_idx} frames in {t_total:.1f}s  ({frame_idx/t_total:.1f} fps)")
    print(f"💾 Output saved: {OUTPUT_PATH}")
    print(f"{'═'*50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Highway Vehicle Counter")
    parser.add_argument("--source", default=VIDEO_PATH,
                        help="Video file path, RTSP URL, or webcam index (default: Highway Video.mp4)")
    args = parser.parse_args()
    run(args.source)
