import os
import time
import cv2
import numpy as np
import queue
from ultralytics import YOLO

# COCO Class IDs for vehicles, pedestrians, and stopping infrastructure
TARGET_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign"
}

# Sub-group for collision proximity checks (vehicles & pedestrians)
COLLISION_HAZARD_CLASSES = {0, 1, 2, 3, 5, 7}
INFRASTRUCTURE_CLASSES = {9, 11}

# Approximate real-world dimensions (in meters) for hybrid monocular distance estimation
REAL_HEIGHTS = {
    0: 1.70,   # person
    1: 1.10,   # bicycle
    2: 1.50,   # car
    3: 1.20,   # motorcycle
    5: 3.20,   # bus
    7: 3.00,   # truck
    9: 1.00,   # traffic light
    11: 0.75   # stop sign
}

REAL_WIDTHS = {
    0: 0.50,   # person
    1: 0.60,   # bicycle
    2: 1.80,   # car
    3: 0.80,   # motorcycle
    5: 2.55,   # bus
    7: 2.50,   # truck
    9: 0.35,   # traffic light
    11: 0.75   # stop sign
}

# Distinct UI colors (BGR) for detected classes
CLASS_COLORS = {
    0: (255, 178, 50),   # person
    1: (255, 215, 0),    # bicycle
    2: (0, 255, 127),    # car
    3: (0, 215, 255),    # motorcycle
    5: (255, 105, 180),  # bus
    7: (238, 130, 238),  # truck
    9: (0, 255, 255),    # traffic light
    11: (50, 100, 255)   # stop sign
}

# Fixed grid of 20 sample tracking points on the asphalt patch for lightweight Lucas-Kanade visual odometry
EGO_GRID_POINTS = np.array([
    [[float(x), float(y)]]
    for x in np.linspace(15, 85, 5)
    for y in np.linspace(10, 50, 4)
], dtype=np.float32)



def get_ego_lane_polygon(frame_w, frame_h):
    """
    Returns a perspective trapezoid representing the ego driving lane.
    Calibrated to standard forward dashcam perspective so oncoming lanes across the median are excluded.
    """
    top_y = int(frame_h * 0.52)
    bottom_y = int(frame_h * 0.96)
    top_left_x = int(frame_w * 0.45)
    top_right_x = int(frame_w * 0.56)
    bottom_left_x = int(frame_w * 0.28)
    bottom_right_x = int(frame_w * 0.76)

    return np.array([
        [bottom_left_x, bottom_y],
        [top_left_x, top_y],
        [top_right_x, top_y],
        [bottom_right_x, bottom_y]
    ], dtype=np.int32)


def is_point_in_polygon(point, polygon):
    """Checks if a 2D point (x, y) lies inside the given polygon."""
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


def estimate_hybrid_distance(cls_id, x1, y1, x2, y2, frame_w, frame_h, focal_length):
    """
    Estimates object distance (in meters) using a hybrid height + width pinhole model.
    If the bounding box is clipped at the bottom or top border of the frame (occlusion),
    height-based distance overestimates, so width-based distance is weighted more heavily.
    """
    box_w = max(1.0, float(x2 - x1))
    box_h = max(1.0, float(y2 - y1))

    real_h = REAL_HEIGHTS.get(cls_id, 1.50)
    real_w = REAL_WIDTHS.get(cls_id, 1.80)

    dist_from_h = (focal_length * real_h) / box_h
    dist_from_w = (focal_length * real_w) / box_w

    # Check if the object's bottom or top is clipped by the camera frame
    vertically_clipped = (y2 >= int(frame_h * 0.96)) or (y1 <= int(frame_h * 0.03))
    if vertically_clipped:
        return min(dist_from_h, dist_from_w)

    # Blend height and width estimates (height is less sensitive to vehicle yaw angle)
    return 0.65 * dist_from_h + 0.35 * dist_from_w


def classify_traffic_light_color(frame, x1, y1, x2, y2):
    """
    Analyzes the HSV color space and vertical zone geometry of a traffic light bounding box
    to detect Red (top), Yellow (middle), or Green (bottom) state while rejecting housing/background noise.
    """
    roi = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if roi.size == 0 or roi.shape[0] < 6 or roi.shape[1] < 4:
        return None

    rh, rw = roi.shape[:2]
    # Crop 18% horizontal and 8% vertical margins to exclude yellow housing borders and background foliage
    pad_x = int(rw * 0.18)
    pad_y = int(rh * 0.08)
    inner = roi[pad_y:max(pad_y + 1, rh - pad_y), pad_x:max(pad_x + 1, rw - pad_x)]
    if inner.size == 0 or inner.shape[0] < 3 or inner.shape[1] < 2:
        inner = roi

    ih, iw = inner.shape[:2]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)

    red_mask = cv2.inRange(hsv, (0, 120, 150), (10, 255, 255)) | cv2.inRange(hsv, (165, 120, 150), (180, 255, 255))
    yellow_mask = cv2.inRange(hsv, (15, 120, 160), (35, 255, 255))
    green_mask = cv2.inRange(hsv, (40, 100, 140), (95, 255, 255))

    # Weight activations by standard vertical traffic light zones (top=Red, mid=Yellow, bottom=Green)
    t1 = max(1, ih // 3)
    t2 = max(t1 + 1, (2 * ih) // 3)
    red_score = cv2.countNonZero(red_mask[:t2, :]) * 1.25 + cv2.countNonZero(red_mask[t2:, :]) * 0.4
    yellow_score = cv2.countNonZero(yellow_mask[max(0, ih // 5):min(ih, (4 * ih) // 5), :]) * 1.15
    green_score = cv2.countNonZero(green_mask[t1:, :]) * 1.25 + cv2.countNonZero(green_mask[:t1, :]) * 0.4

    max_score = max(red_score, yellow_score, green_score)
    min_threshold = max(3.0, float(ih * iw) * 0.035)
    if max_score < min_threshold:
        return None

    if max_score == red_score:
        return "RED"
    elif max_score == yellow_score:
        return "YLW"
    return "GRN"



def get_best_model_and_device():
    """
    Selects the optimal model format and hardware accelerator:
    1. NVIDIA CUDA GPU (e.g. RTX 4070 Ti) via PyTorch/CUDA
    2. Intel Iris Xe GPU / Arc via OpenVINO
    3. Universal ONNX or PyTorch fallback on optimized CPU
    """
    # 1. NVIDIA CUDA Acceleration (Desktop / Laptop with NVIDIA dGPU)
    try:
        import torch
        if torch.cuda.is_available():
            if os.path.exists("yolo11n.engine"):
                return YOLO("yolo11n.engine"), 0, "yolo11n.engine (TensorRT)"
            if os.path.exists("yolo11n.pt"):
                return YOLO("yolo11n.pt"), 0, f"yolo11n.pt (CUDA: {torch.cuda.get_device_name(0)})"
    except Exception:
        pass

    # 2. Intel Iris Xe GPU / Arc Acceleration via OpenVINO
    if os.path.exists("yolo11n_openvino_model"):
        try:
            import openvino as ov
            core = ov.Core()
            if "GPU" in core.available_devices:
                return YOLO("yolo11n_openvino_model", task="detect"), "intel:gpu", "yolo11n_openvino_model (Intel Iris Xe GPU)"
            else:
                return YOLO("yolo11n_openvino_model", task="detect"), "intel:cpu", "yolo11n_openvino_model (OpenVINO CPU)"
        except Exception:
            return YOLO("yolo11n_openvino_model", task="detect"), "intel:cpu", "yolo11n_openvino_model (OpenVINO CPU)"

    # 3. Universal ONNX Runtime Acceleration
    if os.path.exists("yolo11n.onnx"):
        return YOLO("yolo11n.onnx"), "cpu", "yolo11n.onnx (ONNXRuntime CPU)"

    # 4. Standard Fallback
    return YOLO("yolo11n.pt"), "cpu", "yolo11n.pt (PyTorch CPU)"


def _open_road_capture(video_source):
    capture = cv2.VideoCapture(video_source)
    if isinstance(video_source, str) and (not capture.isOpened() or not capture.grab()):
        capture.release()
        capture = cv2.VideoCapture(video_source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    return capture


def run_road_monitor(output_queue, shared_state, video_source="road_camera_videos/test_video.mp4"):
    """Worker function for Road Monitoring with ByteTrack, Hybrid Distance, TTC, and Cut-In Prediction."""
    model, target_device, model_desc = get_best_model_and_device()
    print(f"\n[Road Monitor] Initialized: {model_desc}")

    # On dedicated CUDA or Intel GPU, run every frame at imgsz=640 for zero-jitter tracking;
    # on CPU fallback, use interleaved frames at imgsz=480 to maintain real-time framerate.
    is_gpu_accelerated = (target_device == 0) or (target_device == "intel:gpu")
    infer_imgsz = 640 if is_gpu_accelerated else 480

    current_source = video_source
    capture = _open_road_capture(current_source)

    filter_class_ids = list(TARGET_CLASSES.keys())

    # Track history per track_id with decoupled center + size EMA smoothing & hazard hysteresis
    track_history = {}
    EMA_ALPHA_POS = 0.45    # Smoothing for box center (cx, cy) — responsive to motion
    EMA_ALPHA_SIZE = 0.20   # Strong smoothing for box dimensions (w, h) — prevents size breathing/jitter
    EMA_ALPHA_DIST = 0.22   # Temporal smoothing for monocular distance estimation
    EMA_ALPHA_SPEED = 0.20  # Temporal smoothing for longitudinal closing speed
    EMA_ALPHA_VEL = 0.22    # Temporal smoothing for 2D lateral velocity
    PREDICTION_HORIZON_S = 1.0  # Look-ahead time in seconds for lateral cut-in / pedestrian crossing

    # Global alert hold counters (hysteresis) so warnings don't flicker on/off between frames
    collision_hold_frames = 0
    cut_in_hold_frames = 0
    last_cut_in_msg = None

    # Host vehicle ego-motion detection state
    prev_road_gray = None
    smoothed_ego_flow = 0.0

    # Framerate limiter: match native video FPS for real-time playback
    raw_fps = capture.get(cv2.CAP_PROP_FPS)
    target_fps = raw_fps if (raw_fps and 1.0 <= raw_fps <= 120.0) else 30.0
    frame_interval = 1.0 / target_fps

    prev_frame_time = time.perf_counter()
    fps = 0.0

    # Interleaved tracking state (used only when falling back to CPU)
    frame_count = 0
    cached_visual_objects = []
    cached_collision_warning = False
    cached_cut_in_warning = None
    cached_stop_infra_warning = None
    cached_has_lead = False
    cached_closest_dist = float('inf')
    cached_closest_ttc = float('inf')
    cached_active_ids = set()

    while shared_state.get("running", True):
        loop_start = time.perf_counter()

        # Check if user requested hot-swapping the road video source via [N] key
        requested_source = shared_state.get("road_video_source", current_source)
        if requested_source != current_source:
            capture.release()
            current_source = requested_source
            capture = _open_road_capture(current_source)
            raw_fps = capture.get(cv2.CAP_PROP_FPS)
            target_fps = raw_fps if (raw_fps and 1.0 <= raw_fps <= 120.0) else 30.0
            frame_interval = 1.0 / target_fps
            track_history.clear()
            cached_visual_objects.clear()
            collision_hold_frames = 0
            cut_in_hold_frames = 0
            last_cut_in_msg = None
            prev_road_gray = None
            smoothed_ego_flow = 0.0
            frame_count = 1  # Force next frame to be a full detection frame
            if getattr(model, "predictor", None) is not None and getattr(model.predictor, "trackers", None):
                try:
                    model.predictor.trackers[0].reset()
                except Exception:
                    pass

        ret, frame = capture.read()

        if not ret:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            track_history.clear()
            collision_hold_frames = 0
            cut_in_hold_frames = 0
            last_cut_in_msg = None
            prev_road_gray = None
            smoothed_ego_flow = 0.0
            ret, frame = capture.read()
            if not ret:
                time.sleep(0.05)
                continue

        # Downscale >720p frames up front so YOLO preprocessing, optical flow, drawing, and IPC
        # all operate at a fast 1280x720 budget (~12ms total loop time for locked 30 FPS)
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)

        now = time.perf_counter()
        dt = max(1e-3, now - prev_frame_time)
        prev_frame_time = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        frame_h, frame_w, _ = frame.shape
        frame_area = frame_w * frame_h
        focal_length = frame_w * 0.8

        # -------------------------------------------------------------
        # 1. Host Vehicle Ego-Motion Estimation (Visual Odometry)
        # -------------------------------------------------------------
        # Sample symmetric road asphalt patches (left & right lower road edges) and use median
        # optical flow so passing vehicles on one side do not trigger false ego-motion when stopped.
        roi_y1 = int(frame_h * 0.85)
        roi_y2 = int(frame_h * 0.98)
        left_patch = frame[roi_y1:roi_y2, int(frame_w * 0.05):int(frame_w * 0.23)]
        right_patch = frame[roi_y1:roi_y2, int(frame_w * 0.77):int(frame_w * 0.95)]
        left_gray = cv2.resize(cv2.cvtColor(left_patch, cv2.COLOR_BGR2GRAY), (50, 60))
        right_gray = cv2.resize(cv2.cvtColor(right_patch, cv2.COLOR_BGR2GRAY), (50, 60))
        road_gray_small = np.hstack((left_gray, right_gray))

        if prev_road_gray is not None:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_road_gray, road_gray_small, EGO_GRID_POINTS, None,
                winSize=(15, 15), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
            )
            good_next = next_pts[status == 1]
            good_orig = EGO_GRID_POINTS[status == 1]
            if len(good_next) >= 4:
                flow_mag = float(np.median(np.hypot(good_next[:, 0] - good_orig[:, 0], good_next[:, 1] - good_orig[:, 1])))
                smoothed_ego_flow = 0.7 * smoothed_ego_flow + 0.3 * flow_mag
            else:
                smoothed_ego_flow = 0.7 * smoothed_ego_flow
        else:
            smoothed_ego_flow = 0.0
        prev_road_gray = road_gray_small

        ego_is_moving = smoothed_ego_flow > 0.6

        # Dynamic sensitivity boost if Driver Monitor reports inattention while vehicle is moving (Sensor Fusion)
        driver_tel = shared_state.get("driver_telemetry", {})
        driver_inattentive = ego_is_moving and (
            driver_tel.get("is_distracted", False)
            or driver_tel.get("is_drowsy", False)
            or driver_tel.get("face_missing", False)
        )
        ttc_threshold = 3.2 if driver_inattentive else 2.4
        collision_dist_threshold = 28.0 if driver_inattentive else 20.0

        # Build and draw perspective ego-lane trapezoid (ROI-bounded alpha blending)
        lane_poly = get_ego_lane_polygon(frame_w, frame_h)
        rx, ry, rw, rh = cv2.boundingRect(lane_poly)
        rx1, ry1 = max(0, rx), max(0, ry)
        rx2, ry2 = min(frame_w, rx + rw), min(frame_h, ry + rh)

        roi = frame[ry1:ry2, rx1:rx2]
        roi_overlay = roi.copy()
        lane_poly_roi = lane_poly - np.array([rx1, ry1])
        lane_color = (0, 100, 240) if driver_inattentive else (0, 180, 80)
        cv2.fillPoly(roi_overlay, [lane_poly_roi], lane_color)
        cv2.addWeighted(roi_overlay, 0.12, roi, 0.88, 0, roi)
        cv2.polylines(frame, [lane_poly], isClosed=True, color=(0, 200, 100), thickness=2)

        # Run every frame on GPU for smooth ByteTrack Kalman tracking; interleave only on CPU
        frame_count += 1
        is_detection_frame = True if is_gpu_accelerated else (frame_count % 2 == 0)

        lane_center_x = (lane_poly[0][0] + lane_poly[3][0]) / 2.0

        if is_detection_frame:
            results = model.track(
                frame,
                classes=filter_class_ids,
                imgsz=infer_imgsz,
                conf=0.40,
                iou=0.5,
                persist=True,
                tracker="bytetrack.yaml",
                stream=True,
                verbose=False,
                device=target_device
            )

            active_ids = set()
            raw_collision_detected = False
            raw_cut_in_msg = None
            stop_infra_warning = None
            has_lead_in_lane = False
            closest_distance = float('inf')
            closest_ttc = float('inf')
            new_visual_objects = []

            for r in results:
                if r.boxes:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        if cls_id not in TARGET_CLASSES:
                            continue

                        track_id = int(box.id[0]) if box.id is not None else None
                        raw_x1, raw_y1, raw_x2, raw_y2 = map(float, box.xyxy[0])
                        raw_cx = (raw_x1 + raw_x2) * 0.5
                        raw_cy = (raw_y1 + raw_y2) * 0.5
                        raw_w = max(1.0, raw_x2 - raw_x1)
                        raw_h = max(1.0, raw_y2 - raw_y1)

                        # Decoupled EMA smoothing: fast center tracking + steady width/height smoothing
                        ttc = None
                        closing_speed = 0.0
                        closing_frames = 0
                        hazard_frames = 0
                        cutin_frames = 0
                        vx, vy = 0.0, 0.0

                        if track_id is not None:
                            active_ids.add(track_id)
                            if track_id in track_history:
                                prev = track_history[track_id]
                                track_dt = max(1e-3, now - prev["time"])

                                scx = EMA_ALPHA_POS * raw_cx + (1.0 - EMA_ALPHA_POS) * prev["scx"]
                                scy = EMA_ALPHA_POS * raw_cy + (1.0 - EMA_ALPHA_POS) * prev["scy"]
                                sw = EMA_ALPHA_SIZE * raw_w + (1.0 - EMA_ALPHA_SIZE) * prev["sw"]
                                sh = EMA_ALPHA_SIZE * raw_h + (1.0 - EMA_ALPHA_SIZE) * prev["sh"]

                                sx1, sy1 = scx - sw * 0.5, scy - sh * 0.5
                                sx2, sy2 = scx + sw * 0.5, scy + sh * 0.5

                                raw_distance_m = estimate_hybrid_distance(
                                    cls_id, sx1, sy1, sx2, sy2, frame_w, frame_h, focal_length
                                )
                                distance_m = (
                                    EMA_ALPHA_DIST * raw_distance_m
                                    + (1.0 - EMA_ALPHA_DIST) * prev["dist"]
                                )

                                bottom_cx = scx
                                bottom_cy = sy2

                                d_diff = prev["dist"] - distance_m
                                inst_speed = float(np.clip(d_diff / track_dt, -25.0, 35.0))
                                closing_speed = (
                                    EMA_ALPHA_SPEED * inst_speed
                                    + (1.0 - EMA_ALPHA_SPEED) * prev["speed"]
                                )

                                prev_cf = prev.get("closing_frames", 0)
                                if d_diff > 0.025:
                                    closing_frames = min(20, prev_cf + 1)
                                elif d_diff < -0.035:
                                    closing_frames = max(0, prev_cf - 2)
                                else:
                                    closing_frames = max(0, prev_cf - 1)

                                if closing_speed > 1.2 and closing_frames >= 4:
                                    ttc = distance_m / closing_speed

                                inst_vx = (bottom_cx - prev["cx"]) / track_dt
                                inst_vy = (bottom_cy - prev["cy"]) / track_dt
                                vx = EMA_ALPHA_VEL * inst_vx + (1.0 - EMA_ALPHA_VEL) * prev["vx"]
                                vy = EMA_ALPHA_VEL * inst_vy + (1.0 - EMA_ALPHA_VEL) * prev["vy"]
                                hazard_frames = prev.get("hazard_frames", 0)
                                cutin_frames = prev.get("cutin_frames", 0)
                            else:
                                scx, scy, sw, sh = raw_cx, raw_cy, raw_w, raw_h
                                sx1, sy1, sx2, sy2 = raw_x1, raw_y1, raw_x2, raw_y2
                                distance_m = estimate_hybrid_distance(
                                    cls_id, sx1, sy1, sx2, sy2, frame_w, frame_h, focal_length
                                )
                                bottom_cx = scx
                                bottom_cy = sy2
                        else:
                            scx, scy, sw, sh = raw_cx, raw_cy, raw_w, raw_h
                            sx1, sy1, sx2, sy2 = raw_x1, raw_y1, raw_x2, raw_y2
                            distance_m = estimate_hybrid_distance(
                                cls_id, sx1, sy1, sx2, sy2, frame_w, frame_h, focal_length
                            )
                            bottom_cx = scx
                            bottom_cy = sy2

                        x1, y1, x2, y2 = int(round(sx1)), int(round(sy1)), int(round(sx2)), int(round(sy2))
                        box_w = max(1, x2 - x1)
                        box_h = max(1, y2 - y1)
                        box_area = box_w * box_h

                        # Resolution-invariant lateral velocity (fraction of frame width per second)
                        norm_vx = vx / max(1.0, float(frame_w))

                        # Reject oncoming traffic on the left opposing lane (moving rapidly outward to the left edge)
                        is_oncoming_left = (bottom_cx < frame_w * 0.42) and (norm_vx < -0.025)

                        # Require bottom center to be inside ego polygon AND not oncoming opposing traffic
                        in_path = (
                            not is_oncoming_left
                            and is_point_in_polygon((bottom_cx, bottom_cy), lane_poly)
                        )
                        pred_cx = bottom_cx + vx * PREDICTION_HORIZON_S
                        pred_cy = bottom_cy + vy * PREDICTION_HORIZON_S

                        moving_towards_center = abs(pred_cx - lane_center_x) < abs(bottom_cx - lane_center_x)
                        instant_cut_in = (
                            ego_is_moving
                            and not in_path
                            and not is_oncoming_left
                            and cls_id in COLLISION_HAZARD_CLASSES
                            and abs(norm_vx) > 0.035
                            and moving_towards_center
                            and is_point_in_polygon((pred_cx, pred_cy), lane_poly)
                            and distance_m < 18.0
                        )

                        # Debounce cut-in state per track (clear immediately if ego vehicle is stopped)
                        if not ego_is_moving:
                            cutin_frames = 0
                        elif instant_cut_in:
                            cutin_frames = min(10, cutin_frames + 2)
                        else:
                            cutin_frames = max(0, cutin_frames - 1)
                        will_enter_path = ego_is_moving and (cutin_frames >= 4)

                        # Only track closest lead distance and TTC for hazard objects in or entering ego path
                        if cls_id in COLLISION_HAZARD_CLASSES and (in_path or will_enter_path):
                            if distance_m < closest_distance:
                                closest_distance = distance_m
                            if ttc is not None and ttc < closest_ttc:
                                closest_ttc = ttc

                        depth_ratio = box_area / frame_area

                        extra_tag = ""
                        if cls_id == 9:
                            tl_state = classify_traffic_light_color(frame, x1, y1, x2, y2)
                            if tl_state:
                                extra_tag = f" [{tl_state}]"
                                if ego_is_moving and tl_state == "RED" and distance_m < 30.0:
                                    stop_infra_warning = f"RED LIGHT AHEAD ({distance_m:.1f}m)"
                        elif cls_id == 11 and ego_is_moving and distance_m < 25.0:
                            stop_infra_warning = f"STOP SIGN AHEAD ({distance_m:.1f}m)"

                        is_ttc_hazard = (
                            ego_is_moving
                            and ttc is not None
                            and ttc < ttc_threshold
                            and distance_m < collision_dist_threshold
                            and closing_speed > 1.8
                            and closing_frames >= 5
                        )

                        is_creep_hazard = ego_is_moving and (distance_m < 2.8 or (depth_ratio > 0.18 and closing_speed > 0.8))

                        instant_collision_hazard = (
                            ego_is_moving
                            and cls_id in COLLISION_HAZARD_CLASSES
                            and in_path
                            and (is_ttc_hazard or is_creep_hazard)
                        )

                        # Debounce collision hazard state per track (clear immediately if ego vehicle is stopped)
                        if not ego_is_moving:
                            hazard_frames = 0
                        elif instant_collision_hazard:
                            hazard_frames = min(12, hazard_frames + 2)
                        else:
                            hazard_frames = max(0, hazard_frames - 1)
                        is_collision_hazard = ego_is_moving and (hazard_frames >= 4 if track_id is not None else instant_collision_hazard)

                        if track_id is not None:
                            track_history[track_id] = {
                                "scx": scx, "scy": scy, "sw": sw, "sh": sh,
                                "dist": distance_m,
                                "speed": closing_speed,
                                "closing_frames": closing_frames,
                                "hazard_frames": hazard_frames,
                                "cutin_frames": cutin_frames,
                                "cx": bottom_cx,
                                "cy": bottom_cy,
                                "vx": vx,
                                "vy": vy,
                                "time": now
                            }

                        if in_path and cls_id in COLLISION_HAZARD_CLASSES:
                            has_lead_in_lane = True

                        if is_collision_hazard:
                            raw_collision_detected = True
                            box_color = (0, 0, 255)
                            thickness = 3
                            status_tag = " [COLLISION HAZARD]"
                        elif will_enter_path:
                            raw_cut_in_msg = f"CUT-IN: {TARGET_CLASSES[cls_id].upper()} ({distance_m:.1f}m)"
                            box_color = (0, 69, 255)
                            thickness = 3
                            status_tag = " [CUT-IN]"
                        elif in_path and cls_id in COLLISION_HAZARD_CLASSES:
                            if not ego_is_moving:
                                box_color = (0, 215, 255)
                                status_tag = " [STOPPED]"
                            else:
                                box_color = (0, 165, 255)
                                status_tag = " [IN LANE]"
                            thickness = 2
                        else:
                            box_color = CLASS_COLORS.get(cls_id, (0, 255, 0))
                            status_tag = ""
                            thickness = 2

                        id_prefix = f"#{track_id} " if track_id is not None else ""
                        ttc_suffix = f" | TTC:{ttc:.1f}s" if (ego_is_moving and ttc is not None and ttc < 5.0 and (in_path or will_enter_path)) else ""
                        label = f"{id_prefix}{TARGET_CLASSES[cls_id]}{extra_tag} {conf:.2f} | {distance_m:.1f}m{ttc_suffix}{status_tag}"

                        new_visual_objects.append({
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "box_color": box_color, "thickness": thickness,
                            "label": label,
                            "is_collision_hazard": is_collision_hazard,
                            "will_enter_path": will_enter_path,
                            "bottom_cx": bottom_cx, "bottom_cy": bottom_cy,
                            "pred_cx": pred_cx, "pred_cy": pred_cy,
                            "vx": vx, "vy": vy
                        })

            # Global alert hold (hysteresis) — immediately clear if ego vehicle is stopped
            if not ego_is_moving:
                collision_hold_frames = 0
                cut_in_hold_frames = 0
                last_cut_in_msg = None
            else:
                if raw_collision_detected:
                    collision_hold_frames = 8
                else:
                    collision_hold_frames = max(0, collision_hold_frames - 1)

                if raw_cut_in_msg is not None:
                    cut_in_hold_frames = 6
                    last_cut_in_msg = raw_cut_in_msg
                else:
                    cut_in_hold_frames = max(0, cut_in_hold_frames - 1)

            collision_warning = ego_is_moving and (collision_hold_frames > 0)
            cut_in_warning = last_cut_in_msg if (ego_is_moving and cut_in_hold_frames > 0) else None

            # Cache state for intermediate prediction frames (when on CPU fallback)
            cached_visual_objects = new_visual_objects
            cached_active_ids = active_ids
            cached_collision_warning = collision_warning
            cached_cut_in_warning = cut_in_warning
            cached_stop_infra_warning = stop_infra_warning
            cached_has_lead = has_lead_in_lane
            cached_closest_dist = closest_distance
            cached_closest_ttc = closest_ttc

        else:
            # 2. Predictive Interpolation Pass (CPU fallback only)
            if getattr(model, "predictor", None) is not None and getattr(model.predictor, "trackers", None):
                try:
                    tracker = model.predictor.trackers[0]
                    active_stracks = [t for t in tracker.tracked_stracks if t.is_activated]
                    if active_stracks:
                        tracker.strack_pool.multi_predict(active_stracks)
                except Exception:
                    pass

            active_ids = cached_active_ids
            collision_warning = cached_collision_warning
            cut_in_warning = cached_cut_in_warning
            stop_infra_warning = cached_stop_infra_warning
            has_lead_in_lane = cached_has_lead
            closest_distance = cached_closest_dist
            closest_ttc = cached_closest_ttc

            # Update object positions with projected 2D velocities
            for obj in cached_visual_objects:
                dx = int(obj["vx"] * dt)
                dy = int(obj["vy"] * dt)
                obj["x1"] = int(np.clip(obj["x1"] + dx, 0, frame_w - 1))
                obj["y1"] = int(np.clip(obj["y1"] + dy, 0, frame_h - 1))
                obj["x2"] = int(np.clip(obj["x2"] + dx, 0, frame_w - 1))
                obj["y2"] = int(np.clip(obj["y2"] + dy, 0, frame_h - 1))
                obj["bottom_cx"] += dx
                obj["bottom_cy"] += dy
                obj["pred_cx"] += dx
                obj["pred_cy"] += dy

        # Render all visual objects (both detection and prediction frames)
        for obj in cached_visual_objects:
            x1, y1, x2, y2 = obj["x1"], obj["y1"], obj["x2"], obj["y2"]
            box_color = obj["box_color"]
            thickness = obj["thickness"]
            label = obj["label"]

            if obj["will_enter_path"]:
                cv2.arrowedLine(
                    frame,
                    (int(obj["bottom_cx"]), int(obj["bottom_cy"])),
                    (int(np.clip(obj["pred_cx"], 0, frame_w - 1)), int(np.clip(obj["pred_cy"], 0, frame_h - 1))),
                    (0, 0, 255),
                    2,
                    tipLength=0.25
                )

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

            font_scale = 0.5
            font_thickness = 1
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )

            label_y1 = max(0, y1 - label_h - 8)
            cv2.rectangle(
                frame,
                (x1, label_y1),
                (x1 + label_w + 6, label_y1 + label_h + baseline + 4),
                box_color,
                cv2.FILLED
            )

            text_color = (255, 255, 255) if (obj["is_collision_hazard"] or obj["will_enter_path"]) else (0, 0, 0)
            cv2.putText(
                frame,
                label,
                (x1 + 3, label_y1 + label_h + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                font_thickness
            )

        # Prune stale tracks older than 2 seconds
        stale_ids = [tid for tid, data in track_history.items() if tid not in active_ids and (now - data["time"]) > 2.0]
        for tid in stale_ids:
            del track_history[tid]

        # HUD Telemetry & Warnings Overlay on Road Frame
        motion_str = "MOVING" if ego_is_moving else "STOPPED"
        cv2.putText(frame, f"Road FPS: {fps:.1f} | Ego: {motion_str} | Tracked: {len(active_ids)}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if collision_warning:
            cv2.putText(frame, "BRAKE! COLLISION RISK!", (50, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
        elif cut_in_warning:
            cv2.putText(frame, cut_in_warning, (50, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 69, 255), 3)
        elif stop_infra_warning:
            cv2.putText(frame, stop_infra_warning, (50, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)

        # Update shared road telemetry for dashboard compositor & threat fusion
        if collision_warning:
            road_status_str = "COLLISION RISK"
        elif cut_in_warning:
            road_status_str = "CUT-IN DETECTED"
        elif stop_infra_warning:
            road_status_str = "INFRASTRUCTURE STOP"
        elif has_lead_in_lane:
            if not ego_is_moving:
                road_status_str = f"STOPPED IN TRAFFIC ({closest_distance:.1f}m)" if closest_distance != float('inf') else "STOPPED IN TRAFFIC"
            else:
                road_status_str = f"FOLLOWING LEAD ({closest_distance:.1f}m)" if closest_distance != float('inf') else "FOLLOWING LEAD"
        else:
            road_status_str = "LANE CLEAR"

        shared_state["road_telemetry"] = {
            "status": road_status_str,
            "collision_warning": collision_warning,
            "cut_in_warning": cut_in_warning,
            "stop_infra_warning": stop_infra_warning,
            "tracked_count": len(active_ids),
            "closest_distance": float(closest_distance) if closest_distance != float('inf') else None,
            "closest_ttc": float(closest_ttc) if closest_ttc != float('inf') else None,
            "ego_is_moving": ego_is_moving,
            "driver_inattentive_boost": driver_inattentive,
            "fps": float(fps)
        }

        # Downscale frame for IPC transmission if above 720p (saves 60-75% IPC memory bandwidth)
        if frame_w > 1280:
            tx_frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        else:
            tx_frame = frame

        try:
            output_queue.put(tx_frame, block=False)
        except queue.Full:
            pass

        # Framerate limiter: sleep remaining time to match native video FPS
        elapsed = time.perf_counter() - loop_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    capture.release()
