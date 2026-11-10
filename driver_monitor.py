import math
import time
import cv2
import mediapipe as mp
import numpy as np
import queue
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Calibration & Temporal Debounce Configuration
CALIBRATION_DURATION_S = 3.0       # Seconds to record neutral driver baseline at startup
EAR_DROP_RATIO = 0.72              # Drowsy threshold = 72% of calibrated open-eye EAR
FALLBACK_EAR_THRESHOLD = 0.20      # Fallback if calibration EAR is out of normal range
MAR_YAWN_THRESHOLD = 0.60          # Mouth Aspect Ratio threshold for yawning
YAWN_TIME_THRESHOLD_S = 1.8        # Seconds of wide mouth opening to register a yawn
DROWSY_TIME_THRESHOLD_S = 1.2      # Seconds of continuous eye closure before drowsy alert
DISTRACTED_TIME_THRESHOLD_S = 1.5  # Seconds of looking away before distraction alert
FACE_MISSING_THRESHOLD_S = 1.5     # Seconds without a detected face before missing alert
YAW_DEVIATION_THRESHOLD_DEG = 25.0
PITCH_DOWN_DEVIATION_DEG = -16.0   # Looking down relative to neutral pitch (e.g. at phone)
GAZE_DEVIATION_THRESHOLD = 0.12    # Horizontal gaze deviation from calibrated baseline
EMA_ALPHA = 0.35                   # Smoothing factor for EAR, MAR, Head Pose, and Gaze


def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def get_ear(eye_indices, landmarks, width, height):
    pts = [(landmarks[i].x * width, landmarks[i].y * height) for i in eye_indices]
    v1 = calculate_distance(pts[1], pts[5])
    v2 = calculate_distance(pts[2], pts[4])
    h = calculate_distance(pts[0], pts[3])
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def get_mar(landmarks, width, height):
    """
    Calculates the Mouth Aspect Ratio (MAR) using inner lip landmarks to detect yawning.
    Vertical pairs: (13, 14), (82, 87), (312, 317)
    Horizontal corners: (78, 308)
    """
    def pt(idx):
        return (landmarks[idx].x * width, landmarks[idx].y * height)

    v1 = calculate_distance(pt(13), pt(14))
    v2 = calculate_distance(pt(82), pt(87))
    v3 = calculate_distance(pt(312), pt(317))
    h = calculate_distance(pt(78), pt(308))
    if h < 1.0:
        return 0.0
    return (v1 + v2 + v3) / (3.0 * h)


def get_gaze_ratio(eye_points, landmarks, frame_w, frame_h):
    """
    Calculates both horizontal and vertical gaze ratios using 2D vector projection
    along the eye's anatomical axes, making gaze estimation invariant to head roll tilt.
    eye_points: [outer_corner, inner_corner, top_lid, bottom_lid, iris_center]
    Returns (horiz_ratio, vert_ratio) between 0.0 and 1.0.
    """
    outer_x = landmarks[eye_points[0]].x * frame_w
    outer_y = landmarks[eye_points[0]].y * frame_h
    inner_x = landmarks[eye_points[1]].x * frame_w
    inner_y = landmarks[eye_points[1]].y * frame_h
    top_x = landmarks[eye_points[2]].x * frame_w
    top_y = landmarks[eye_points[2]].y * frame_h
    bottom_x = landmarks[eye_points[3]].x * frame_w
    bottom_y = landmarks[eye_points[3]].y * frame_h
    iris_x = landmarks[eye_points[4]].x * frame_w
    iris_y = landmarks[eye_points[4]].y * frame_h

    # Horizontal projection: project (outer -> iris) onto (outer -> inner)
    hx, hy = inner_x - outer_x, inner_y - outer_y
    h_len_sq = hx * hx + hy * hy
    if h_len_sq >= 1.0:
        horiz_ratio = ((iris_x - outer_x) * hx + (iris_y - outer_y) * hy) / h_len_sq
        horiz_ratio = max(0.0, min(1.0, horiz_ratio))
    else:
        horiz_ratio = 0.5

    # Vertical projection: project (top -> iris) onto (top -> bottom)
    vx, vy = bottom_x - top_x, bottom_y - top_y
    v_len_sq = vx * vx + vy * vy
    if v_len_sq >= 1.0:
        vert_ratio = ((iris_x - top_x) * vx + (iris_y - top_y) * vy) / v_len_sq
        vert_ratio = max(0.0, min(1.0, vert_ratio))
    else:
        vert_ratio = 0.5

    return horiz_ratio, vert_ratio


def get_head_pose_from_matrix(transformation_matrix):
    """
    Extracts Euler angles (Pitch, Yaw, Roll in degrees) directly from MediaPipe's
    native 4x4 facial transformation matrix (canonical 3D face model across all 468 landmarks).
    """
    rmat = np.array(transformation_matrix[:3, :3], dtype=np.float64)
    sy = math.hypot(rmat[0, 0], rmat[1, 0])

    if sy > 1e-6:
        pitch = math.degrees(math.atan2(-rmat[2, 1], rmat[2, 2]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = 0.0

    return pitch, yaw, roll


def get_head_pose_fallback(landmarks, frame_w, frame_h):
    """Fallback 6-point solvePnP head pose if transformation matrix is unavailable."""
    image_points = np.array([
        (landmarks[1].x * frame_w, landmarks[1].y * frame_h),
        (landmarks[152].x * frame_w, landmarks[152].y * frame_h),
        (landmarks[33].x * frame_w, landmarks[33].y * frame_h),
        (landmarks[263].x * frame_w, landmarks[263].y * frame_h),
        (landmarks[61].x * frame_w, landmarks[61].y * frame_h),
        (landmarks[291].x * frame_w, landmarks[291].y * frame_h)
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
    ])

    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    dist_coeffs = np.zeros((4, 1))

    _, rotation_vector, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return angles[0], angles[1], angles[2]


def run_driver_monitor(output_queue, shared_state, camera_id=0):
    """Worker function for Driver Monitoring with Auto-Calibration, Yawn (MAR), and Face-Missing Detection."""
    base_options = python.BaseOptions(model_asset_path='tasks/face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_facial_transformation_matrixes=True
    )

    # Smoothed metrics state
    smoothed_ear = None
    smoothed_mar = None
    smoothed_pitch = None
    smoothed_yaw = None
    smoothed_roll = None
    smoothed_gaze_h = None

    # Auto-Calibration state
    is_calibrated = False
    calib_start_time = None
    calib_samples_ear = []
    calib_samples_pitch = []
    calib_samples_yaw = []
    calib_samples_roll = []
    calib_samples_gaze_h = []

    # Personalized Baseline values
    baseline_ear = 0.28
    ear_threshold = FALLBACK_EAR_THRESHOLD
    baseline_pitch = 0.0
    baseline_yaw = 0.0
    baseline_roll = 0.0
    baseline_gaze_h = 0.50

    # Temporal timers for debouncing alerts
    eyes_closed_since = None
    yawning_since = None
    yawn_count = 0
    yawn_registered_for_current = False
    distracted_since = None
    face_missing_since = None

    start_time = time.perf_counter()
    prev_frame_time = start_time
    fps = 0.0

    with vision.FaceLandmarker.create_from_options(options=options) as landmarker:
        capture = cv2.VideoCapture(camera_id)

        # Framerate limiter: match native video FPS (fallback to 30 FPS for webcams)
        raw_fps = capture.get(cv2.CAP_PROP_FPS)
        target_fps = raw_fps if (raw_fps and 1.0 <= raw_fps <= 120.0) else 30.0
        frame_interval = 1.0 / target_fps

        while shared_state.get("running", True):
            loop_start = time.perf_counter()
            frame_available, frame = capture.read()
            if not frame_available:
                if isinstance(camera_id, str):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.01)
                    continue
                time.sleep(0.02)
                continue


            now = time.perf_counter()
            dt = max(1e-3, now - prev_frame_time)
            prev_frame_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            # Check if user requested recalibration via 'c' key
            if shared_state.get("recalibrate", False):
                shared_state["recalibrate"] = False
                is_calibrated = False
                calib_start_time = None
                calib_samples_ear.clear()
                calib_samples_pitch.clear()
                calib_samples_yaw.clear()
                calib_samples_roll.clear()
                calib_samples_gaze_h.clear()
                eyes_closed_since = None
                yawning_since = None
                distracted_since = None
                face_missing_since = None

            # Flip frame horizontally for a more intuitive "mirror" driver view
            frame = cv2.flip(frame, 1)
            frame_h, frame_w, _ = frame.shape

            # Optimization #3: Lightweight 480px scale for MediaPipe Face Landmarker (2.5x speedup)
            if frame_w > 480:
                mp_scale = 480.0 / frame_w
                mp_w, mp_h = 480, max(1, int(frame_h * mp_scale))
                mp_input = cv2.resize(frame, (mp_w, mp_h), interpolation=cv2.INTER_LINEAR)
            else:
                mp_input = frame

            frame_rgb = cv2.cvtColor(mp_input, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # Use monotonically increasing timestamp in ms for temporal landmark tracking
            timestamp_ms = int((now - start_time) * 1000)
            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            gaze_text = "CENTER"
            closed_duration = 0.0
            yawn_duration = 0.0
            distracted_duration = 0.0
            missing_duration = 0.0

            if detection_result.face_landmarks:
                face_missing_since = None
                face_landmarks = detection_result.face_landmarks[0]
                RIGHT_EYE = [33, 160, 158, 133, 153, 144]
                LEFT_EYE = [362, 385, 387, 263, 373, 380]
                INNER_LIPS = [78, 82, 13, 312, 308, 317, 14, 87]

                # 1. Raw EAR & MAR Calculation
                right_ear = get_ear(RIGHT_EYE, face_landmarks, frame_w, frame_h)
                left_ear = get_ear(LEFT_EYE, face_landmarks, frame_w, frame_h)
                raw_ear = (right_ear + left_ear) / 2.0
                smoothed_ear = raw_ear if smoothed_ear is None else (EMA_ALPHA * raw_ear + (1 - EMA_ALPHA) * smoothed_ear)

                raw_mar = get_mar(face_landmarks, frame_w, frame_h)
                smoothed_mar = raw_mar if smoothed_mar is None else (EMA_ALPHA * raw_mar + (1 - EMA_ALPHA) * smoothed_mar)

                # 2. Head Pose via MediaPipe 3D Transformation Matrix (with solvePnP fallback)
                if detection_result.facial_transformation_matrixes:
                    t_mat = detection_result.facial_transformation_matrixes[0]
                    raw_pitch, raw_yaw, raw_roll = get_head_pose_from_matrix(t_mat)
                else:
                    raw_pitch, raw_yaw, raw_roll = get_head_pose_fallback(face_landmarks, frame_w, frame_h)

                smoothed_pitch = raw_pitch if smoothed_pitch is None else (EMA_ALPHA * raw_pitch + (1 - EMA_ALPHA) * smoothed_pitch)
                smoothed_yaw = raw_yaw if smoothed_yaw is None else (EMA_ALPHA * raw_yaw + (1 - EMA_ALPHA) * smoothed_yaw)
                smoothed_roll = raw_roll if smoothed_roll is None else (EMA_ALPHA * raw_roll + (1 - EMA_ALPHA) * smoothed_roll)

                # 3. Gaze Ratio (Irises)
                has_irises = len(face_landmarks) >= 478
                if has_irises:
                    left_h, _ = get_gaze_ratio([33, 133, 159, 145, 468], face_landmarks, frame_w, frame_h)
                    right_h, _ = get_gaze_ratio([263, 362, 386, 374, 473], face_landmarks, frame_w, frame_h)
                    raw_gaze_h = (left_h + right_h) / 2.0
                    smoothed_gaze_h = raw_gaze_h if smoothed_gaze_h is None else (EMA_ALPHA * raw_gaze_h + (1 - EMA_ALPHA) * smoothed_gaze_h)
                else:
                    smoothed_gaze_h = 0.50

                # --- AUTO-CALIBRATION PHASE ---
                if not is_calibrated:
                    if calib_start_time is None:
                        calib_start_time = now
                    elapsed_calib = now - calib_start_time
                    progress = min(1.0, elapsed_calib / CALIBRATION_DURATION_S)

                    # Collect samples when eyes aren't blinking and mouth is closed
                    if raw_ear > 0.15 and raw_mar < 0.45:
                        calib_samples_ear.append(raw_ear)
                        calib_samples_pitch.append(raw_pitch)
                        calib_samples_yaw.append(raw_yaw)
                        calib_samples_roll.append(raw_roll)
                        calib_samples_gaze_h.append(smoothed_gaze_h)

                    # Draw Calibration Progress Overlay
                    bar_w = int(frame_w * 0.6)
                    bar_x = (frame_w - bar_w) // 2
                    bar_y = frame_h // 2 + 40
                    cv2.putText(
                        frame,
                        "CALIBRATING: LOOK STRAIGHT AT ROAD",
                        (max(20, bar_x - 30), bar_y - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 24), (255, 255, 255), 2)
                    cv2.rectangle(frame, (bar_x + 2, bar_y + 2), (bar_x + int((bar_w - 4) * progress), bar_y + 22), (0, 255, 0), -1)

                    if elapsed_calib >= CALIBRATION_DURATION_S and len(calib_samples_ear) >= 5:
                        baseline_ear = float(np.median(calib_samples_ear))
                        ear_threshold = max(0.15, min(0.26, baseline_ear * EAR_DROP_RATIO))
                        baseline_pitch = float(np.median(calib_samples_pitch))
                        baseline_yaw = float(np.median(calib_samples_yaw))
                        baseline_roll = float(np.median(calib_samples_roll))
                        baseline_gaze_h = float(np.median(calib_samples_gaze_h))
                        is_calibrated = True

                # --- ACTIVE MONITORING PHASE (Relative to Calibrated Baseline) ---
                else:
                    rel_pitch = smoothed_pitch - baseline_pitch
                    rel_yaw = smoothed_yaw - baseline_yaw
                    rel_roll = smoothed_roll - baseline_roll
                    rel_gaze_h = smoothed_gaze_h - baseline_gaze_h

                    # 1. Drowsiness Check (EAR eye closure)
                    if smoothed_ear < ear_threshold:
                        if eyes_closed_since is None:
                            eyes_closed_since = now
                        closed_duration = now - eyes_closed_since
                    else:
                        eyes_closed_since = None
                        closed_duration = 0.0

                    # 2. Yawn Detection (MAR mouth opening)
                    if smoothed_mar > MAR_YAWN_THRESHOLD:
                        if yawning_since is None:
                            yawning_since = now
                        yawn_duration = now - yawning_since
                        if yawn_duration >= YAWN_TIME_THRESHOLD_S and not yawn_registered_for_current:
                            yawn_count += 1
                            yawn_registered_for_current = True
                    else:
                        yawning_since = None
                        yawn_duration = 0.0
                        yawn_registered_for_current = False

                    cv2.putText(
                        frame,
                        f"EAR: {smoothed_ear:.2f} (Thr:{ear_threshold:.2f}) | MAR: {smoothed_mar:.2f} | FPS: {fps:.1f}",
                        (30, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 0),
                        2
                    )

                    # 3. Calibrated Head Pose Readout
                    cv2.putText(
                        frame,
                        f"Rel Pitch: {rel_pitch:+.0f}  Yaw: {rel_yaw:+.0f}  Roll: {rel_roll:+.0f} deg | Yawns: {yawn_count}",
                        (30, 68),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 0),
                        2
                    )

                    # 4. Calibrated Gaze Check
                    is_distracted_gaze = False
                    if has_irises:
                        if rel_gaze_h < -GAZE_DEVIATION_THRESHOLD:
                            gaze_text = "RIGHT"
                            is_distracted_gaze = True
                        elif rel_gaze_h > GAZE_DEVIATION_THRESHOLD:
                            gaze_text = "LEFT"
                            is_distracted_gaze = True
                        else:
                            gaze_text = "CENTER"

                        cv2.putText(
                            frame,
                            f"Gaze: {gaze_text} ({rel_gaze_h:+.2f})",
                            (30, 98),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 255),
                            2
                        )

                        for iris_idx in [468, 473]:
                            ix = int(face_landmarks[iris_idx].x * frame_w)
                            iy = int(face_landmarks[iris_idx].y * frame_h)
                            cv2.circle(frame, (ix, iy), 3, (0, 0, 255), -1)

                    # 5. Temporal Debouncing for Distraction
                    instant_distracted = (
                        abs(rel_yaw) > YAW_DEVIATION_THRESHOLD_DEG
                        or rel_pitch < PITCH_DOWN_DEVIATION_DEG
                        or is_distracted_gaze
                    )
                    if instant_distracted:
                        if distracted_since is None:
                            distracted_since = now
                        distracted_duration = now - distracted_since
                    else:
                        distracted_since = None
                        distracted_duration = 0.0

                    # Warnings Overlay (only deploy active alerts when the host vehicle is moving)
                    road_tel = shared_state.get("road_telemetry", {})
                    ego_is_moving = road_tel.get("ego_is_moving", True)
                    if ego_is_moving:
                        if closed_duration >= DROWSY_TIME_THRESHOLD_S:
                            cv2.putText(frame, f"DROWSY WARNING! ({closed_duration:.1f}s)", (30, 140),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                        elif yawn_duration >= YAWN_TIME_THRESHOLD_S:
                            cv2.putText(frame, f"FATIGUE: YAWNING DETECTED! ({yawn_duration:.1f}s)", (30, 140),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 3)

                        if distracted_duration >= DISTRACTED_TIME_THRESHOLD_S:
                            cv2.putText(
                                frame,
                                f"DISTRACTED: EYES OFF ROAD! ({distracted_duration:.1f}s)",
                                (30, 180),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.0,
                                (0, 165, 255),
                                3
                            )

                # Draw base landmarks
                draw_mode = shared_state.get("draw_mode", 0)
                if draw_mode == 0:
                    for landmark in face_landmarks[:468]:
                        x = int(landmark.x * frame_w)
                        y = int(landmark.y * frame_h)
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
                elif draw_mode == 1:
                    for index in RIGHT_EYE + LEFT_EYE + INNER_LIPS:
                        x = int(face_landmarks[index].x * frame_w)
                        y = int(face_landmarks[index].y * frame_h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            else:
                # --- FACE MISSING / CAMERA OCCLUSION HANDLING ---
                eyes_closed_since = None
                yawning_since = None
                distracted_since = None

                if face_missing_since is None:
                    face_missing_since = now
                missing_duration = now - face_missing_since

                cv2.putText(
                    frame,
                    f"No Face Detected | FPS: {fps:.1f}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 165, 255),
                    2
                )

                if missing_duration >= FACE_MISSING_THRESHOLD_S:
                    cv2.putText(
                        frame,
                        f"DRIVER NOT DETECTED! ({missing_duration:.1f}s)",
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 0, 255),
                        3
                    )

            # Update shared driver telemetry for cross-camera sensor fusion
            is_drowsy_flag = is_calibrated and (closed_duration >= DROWSY_TIME_THRESHOLD_S)
            is_distracted_flag = is_calibrated and (distracted_duration >= DISTRACTED_TIME_THRESHOLD_S)
            is_yawning_flag = is_calibrated and (yawn_duration >= YAWN_TIME_THRESHOLD_S)
            is_missing_flag = face_missing_since is not None and (missing_duration >= FACE_MISSING_THRESHOLD_S)

            if is_drowsy_flag:
                driver_status_text = "DROWSY"
            elif is_distracted_flag:
                driver_status_text = "DISTRACTED"
            elif is_yawning_flag:
                driver_status_text = "YAWNING"
            elif is_missing_flag:
                driver_status_text = "NO DRIVER"
            elif not is_calibrated:
                driver_status_text = "CALIBRATING"
            else:
                driver_status_text = "ATTENTIVE"

            shared_state["driver_telemetry"] = {
                "calibrated": is_calibrated,
                "status": driver_status_text,
                "is_drowsy": is_drowsy_flag,
                "is_distracted": is_distracted_flag,
                "is_yawning": is_yawning_flag,
                "face_missing": is_missing_flag,
                "closed_duration": closed_duration,
                "distracted_duration": distracted_duration,
                "missing_duration": missing_duration,
                "yawn_count": yawn_count,
                "ear": float(smoothed_ear) if smoothed_ear is not None else 0.0,
                "mar": float(smoothed_mar) if smoothed_mar is not None else 0.0,
                "rel_pitch": float(smoothed_pitch - baseline_pitch) if is_calibrated and smoothed_pitch is not None else 0.0,
                "rel_yaw": float(smoothed_yaw - baseline_yaw) if is_calibrated and smoothed_yaw is not None else 0.0,
                "gaze": gaze_text,
                "fps": float(fps)
            }

            # Downscale driver frame for IPC transmission if above 640x480
            if frame_w > 640:
                tx_frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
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
