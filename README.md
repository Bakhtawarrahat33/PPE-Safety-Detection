# PPE Detection & Intelligent Traffic System - SafeSite AI

A real-time intelligent vision system capable of parallel multi-camera processing, Personal Protective Equipment (PPE) detection, face recognition for authorized personnel, and highway vehicle tracking/counting.

## 🚀 Key Features

- **Dynamic Multi-Camera Dashboard**: Simultaneously connect and view unlimited webcams, RTSP streams, and DVR cameras straight from the web browser.
- **PPE Detection**: Real-time YOLOv8 detection of Hardhats and Safety Vests.
- **Face Recognition**: Identifies authorized personnel at entrance cameras.
- **Highway Vehicle Counting**: Real-time vehicle classification (Cars, Trucks, Buses, Motorcycles) and lane-crossing counts.
- **Live Alerts Dashboard**: Distinct widgets for live vehicle counts and a historical log of PPE violations with video evidence clips.

---

## 🛠️ Installation & Setup

### 1. Prerequisites

- Python 3.8+
- NVIDIA GPU (Highly Recommended) with CUDA installed
- **Operating System**: Windows or Linux

### 2. Clone & Install Dependencies

Open a terminal in the project folder and run:

```bash
# Install PyTorch with CUDA (adjust command for your CUDA version if needed)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install required packages
pip install ultralytics opencv-python numpy requests fastapi uvicorn python-multipart jinja2 face_recognition
```

### 3. Model Weights

Ensure all `.pt` files are located in the `Weights/` directory:

- `yolov8n.pt`, `yolov8x.pt`
- `best.pt`, `best1.pt`, `check.pt` (PPE models)
- `yolov8m-face-lindevs.pt` (Face detection)

---

## 🖥️ Running the System

The pipeline requires starting the backend server (FastAPI) and the frontend dashboard (HTTP server).

### Step 1: Start the Backend API

The backend handles all heavy YOLO/AI inference processing and hosts the alerts dashboard. Run this in your **first terminal**:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### Step 2: Start the Live Viewer Frontend

The frontend provides the main UI to register cameras and view live AI-processed MJPEG streams. Run this in your **second terminal**:

```bash
python -m http.server 8080
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser.

---

## 📹 Connecting Cameras via the Frontend

Navigate to `http://localhost:8080`. Copy these JSON payloads into the "Register Camera" box to connect your devices. The streams will dynamically appear side-by-side.

**USB Webcam (Camera 1):**

```json
{
  "camera_id": "webcam-1",
  "source": "0",
  "is_entrance": true
}
```

**DVR Camera (e.g. Dahua/Hikvision):**

```json
{
  "camera_id": "dvr-cam-1",
  "source": "rtsp://admin:password@192.168.1.50:554/cam/realmonitor?channel=1&subtype=0",
  "is_entrance": false
}
```

**Yoosee Camera (Using VLC Proxy):**
*Note: Yoosee cameras require running `python run_vlc_proxy.py` in a separate terminal first to translate the encrypted stream.*

```json
{
  "camera_id": "yoosee-1",
  "source": "rtsp://localhost:8554/stream",
  "is_entrance": false
}
```

---

## 🚗 Highway Vehicle Counter

To run the standalone highway vehicle detection and traffic counting system on a video file:

```bash
python run_highway_vehicle_counter.py
```

*(By default, this analyzes `Highway Video.mp4`, counts cars/trucks crossing a virtual line, and posts the live totals to the dashboard).*

---

## � Alerts Dashboard

View real-time traffic statistics and PPE violations at:
👉 **[http://localhost:8001/alerts](http://localhost:8001/alerts)**

- **Top Widget**: Live, real-time vehicle totals (Cars, Trucks, Bikes, Buses).
- **Bottom List**: Log of all PPE violations (No Helmet, No Vest) with timestamps, bounding boxes, and evidence video clips.

---

## � Useful Utility Scripts

- **`find_dvr_ip.py`**: Automatically scans your local network (e.g. `192.168.1.x`) to find the exact IP address of your DVR systems on Port 554.
- **`run_vlc_proxy.py`**: Translates proprietary/encrypted camera feeds (like Yoosee) into standard RTSP URLs that the backend can read.

---

## 📁 Key File Structure

- `app/main.py`: The core FastAPI application.
- `app/services/ppe_stream_worker.py`: The background threading engine managing simultaneous YOLO execution for every connected camera.
- `templates/alerts.html`: The dark-mode UI for the Alerts & Traffic Dashboard.
- `index.html`: The dynamic multi-camera live stream viewer.
- `evidence/`: Auto-generated folder containing .webm video clips of detected violations.
