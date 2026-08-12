# TAPS: Traffic Accident Prevention System
TAPS is a Python-based Proof of Concept (PoC) for an Advanced Driver Assistance System (ADAS). Currently in development, its first module focuses on monitoring driver attention to detect distraction and drowsiness in real-time.

## ⚙️ Architecture & Technology Stack
TAPS is built for real-time inference on edge or consumer hardware, leveraging lightweight, highly optimized AI models.

### Core Frameworks
- Python 3: Core application logic and video capture.
- OpenCV (cv2): Video feed processing and UI visualization.
- uv: Fast Python package and project management.

## Driver Monitoring System (In-Cabin Camera)
The driver monitoring module runs entirely on the CPU to ensure high compatibility and leave room for future GPU-based modules.
- Model: Google MediaPipe Face Mesh
- Methodology:
  - Drowsiness Detection: Calculates the Eye Aspect Ratio (EAR) using 3D facial landmarks to detect micro-sleeps and prolonged eye closure.
  - Distraction Detection: Estimates Head Pose (Pitch, Yaw, Roll) using 2D-to-3D geometric mappings to determine if the driver's gaze is off the road.

## 🚀 Getting Started
### Prerequisites
- Python 3.10+
- uv installed on your system.
- A webcam.

### Installation
1. Clone the repository:
```
git clone https://github.com/yourusername/TAPS.git
cd TAPS
```
2. Sync the dependencies using uv: 
```
uv sync
```
_(Dependencies include opencv-python, mediapipe, and numpy)_

## Running the Project
To run the app:
```
uv run main.py
```
Press ``q`` to exit the video window.
