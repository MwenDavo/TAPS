# TAPS: Traffic Accident Prevention System
TAPS is a real-time, Python-based Proof of Concept (PoC) for an Advanced Driver Assistance System (ADAS). It features intelligent cross-camera sensor fusion combining an in-cabin Driver Monitoring System (DMS) with a forward-facing Road Perception System to detect and prevent road traffic accidents.

## ⚙️ Architecture & Technology Stack
TAPS runs completely independent concurrent processes (bypassing the Python GIL) to deliver real-time multi-stream inference on consumer hardware.

### Core Frameworks
- **Python 3.10+**: Core application logic and asynchronous multiprocessing orchestration.
- **OpenCV (cv2)**: High-performance frame composition, transformation, and unified UI dashboard rendering.
- **MediaPipe (Google)**: High-speed CPU Face Landmarker with 478 landmarks for facial geometry, eye closure, head pose, and gaze tracking.
- **Ultralytics (YOLO11 & ByteTrack)**: Real-time object detection and persistent multi-object tracking for road hazard awareness.
- **uv**: Next-generation Python package and environment management.

---

## 🚘 Modules & Sensor Fusion

### 1. In-Cabin Driver Monitoring System (DMS)
- **Eye Aspect Ratio (EAR)**: Personalized baseline auto-calibration to detect micro-sleeps and prolonged eye closure (debounced with exponential moving average).
- **Mouth Aspect Ratio (MAR)**: Inner-lip tracking for yawn detection and driver fatigue tracking.
- **Head Pose & 3D Gaze Tracking**: Estimates Pitch, Yaw, Roll, and iris gaze angles to detect when the driver's focus deviates from the roadway.
- **Absence / Occlusion Detection**: Immediate alerting when driver face is not visible.

### 2. Forward Road Perception System
- **Deep Tracking (ByteTrack)**: Persistent identification and tracking of vehicles, cyclists, pedestrians, traffic lights, and stop signs.
- **Lane Trajectory & Hybrid Monocular Distance Estimation**: Calculates monocular distances (meters) and dynamic Time-To-Collision (TTC).
- **Predictive Cut-In & Crossing**: Projects 2D trajectory velocities to anticipate vehicles or pedestrians cutting into the host vehicle's lane.
- **Traffic Infrastructure Awareness**: Real-time HSV state classification of traffic lights (Red/Yellow/Green) and stop signs.

### 3. Cross-Camera Threat Fusion (ADAS Logic)
TAPS unifies both camera streams into a coordinated threat matrix:
- **Level 0 (NORMAL)**: Path clear and driver attentive.
- **Level 1 (CAUTION)**: Early traffic deceleration or minor driver fatigue signs (e.g., yawning).
- **Level 2 (WARNING)**: Obstacle closing in our lane OR driver looking away from the road.
- **Level 3 (CRITICAL EMERGENCY)**: Immediate collision hazard / cut-in while the driver is distracted or eyes are closed. Dynamically boosts braking sensitivity and sounds emergency audio warnings.

---

## 🖥️ Unified Safety Dashboard & Controls

Both camera streams are integrated into a single high-definition cockpit dashboard with real-time telemetry:
- **Dynamic View Layouts**:
  - `Split 62/38` (Default): Road dominant forward view with in-cabin driver telemetry.
  - `Split 50/50`: Balanced dual-camera split.
  - `Picture-in-Picture (PiP)`: Full forward road view with an in-cabin camera inset.

### Keyboard Shortcuts
| Key | Action |
|:---:|:---|
| **`v`** | Cycle dashboard layout (Split 62/38 ➔ Split 50/50 ➔ Picture-in-Picture) |
| **`n`** | Cycle forward road test video in real time (`test_video_1.mp4` ➔ `test_video_2.mp4`) |
| **`c`** | Trigger instant neutral baseline auto-recalibration for driver gaze/EAR |
| **`p`** | Cycle facial landmark mesh rendering (Full Mesh ➔ Key Contours ➔ Off) |
| **`m`** | Toggle emergency audio chimes (Mute / Unmute) |
| **`q`** | Gracefully terminate all processes and exit |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11 – 3.12
- `uv` installed (`pip install uv` or via official installer)
- A webcam (for in-cabin driver monitoring)

### Installation
1. Clone the repository:
```bash
git clone https://github.com/yourusername/TAPS.git
cd TAPS
```
2. Sync dependencies:
```bash
uv sync
```

### Running the System
```bash
uv run main.py
```
Optional CLI arguments:
```bash
uv run main.py --road-video road_camera_videos/test_video_1.mp4 --driver-cam 0
```
