import math
import time
import threading
import cv2
import numpy as np

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# Sound debounce state
_last_audio_alert_time = 0.0


def trigger_critical_audio_alert():
    """Triggers an urgent non-blocking dual-tone audio chime on Windows."""
    global _last_audio_alert_time
    now = time.time()
    if not HAS_WINSOUND or (now - _last_audio_alert_time) < 2.0:
        return
    _last_audio_alert_time = now

    def _beep():
        try:
            winsound.Beep(2000, 160)
            winsound.Beep(2400, 220)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


def evaluate_threat_fusion(driver_tel, road_tel):
    """
    Cross-camera sensor fusion evaluating driver alertness against forward road hazards.
    
    Returns:
        level (int): 0 = NORMAL, 1 = CAUTION, 2 = WARNING, 3 = CRITICAL EMERGENCY
        badge_text (str): Concise threat label for header badge
        badge_color (tuple): BGR color tuple
        banner_text (str or None): Large overlay banner text for severe conditions
        requires_audio (bool): Whether audio warning should trigger (ONLY when road hazard + driver inattentive)
    """
    # Unpack Driver Telemetry
    driver_status = driver_tel.get("status", "SEARCHING")
    is_drowsy = driver_tel.get("is_drowsy", False)
    is_distracted = driver_tel.get("is_distracted", False)
    is_yawning = driver_tel.get("is_yawning", False)
    face_missing = driver_tel.get("face_missing", False)
    is_calibrated = driver_tel.get("calibrated", False)

    driver_inattentive = is_drowsy or is_distracted or face_missing

    # Unpack Road Telemetry
    road_status = road_tel.get("status", "SCANNING")
    collision_warn = road_tel.get("collision_warning", False)
    cut_in_warn = road_tel.get("cut_in_warning")
    stop_infra_warn = road_tel.get("stop_infra_warning")
    closest_dist = road_tel.get("closest_distance")
    closest_ttc = road_tel.get("closest_ttc")
    ego_is_moving = road_tel.get("ego_is_moving", True)

    # If the host vehicle is completely stopped (e.g. at a traffic light or in traffic),
    # suppress all collision, cut-in, and driver distraction/fatigue alerts.
    if not ego_is_moving:
        if not is_calibrated:
            return (
                1,
                "SYSTEM INITIALIZING: CALIBRATING DRIVER BASELINE",
                (0, 215, 255),
                None,
                False
            )
        lead_str = f" (LEAD AT {closest_dist:.1f}m)" if (closest_dist is not None and closest_dist < 25.0) else ""
        return (
            0,
            f"VEHICLE STOPPED{lead_str} - SAFE STANDBY",
            (40, 175, 40),
            None,
            False
        )

    # LEVEL 3: CRITICAL EMERGENCY (Immediate collision/cut-in hazard & driver inattentive)
    # Audio alert ONLY triggers when a road risk occurs AND the driver is not paying attention.
    if (collision_warn or cut_in_warn) and driver_inattentive:
        cause = "SLEEPING" if is_drowsy else ("MISSING" if face_missing else "DISTRACTED")
        hazard_desc = "COLLISION IMMINENT" if collision_warn else "CUT-IN / PEDESTRIAN RISK"
        return (
            3,
            f"CRITICAL: {hazard_desc} & DRIVER {cause}!",
            (0, 0, 240),
            f"EMERGENCY: {hazard_desc} AHEAD WHILE DRIVER IS {cause}! BRAKE NOW!",
            True
        )

    # LEVEL 2: HIGH WARNING (Active collision risk OR severe driver impairment)
    if collision_warn:
        dist_str = f" ({closest_dist:.1f}m)" if closest_dist else ""
        return (
            2,
            f"WARNING: COLLISION HAZARD{dist_str}",
            (0, 69, 255),
            f"COLLISION WARNING: VEHICLE IN PATH{dist_str} - BRAKE IMMEDIATELY",
            False
        )

    if cut_in_warn:
        return (
            2,
            f"WARNING: {cut_in_warn}",
            (0, 100, 255),
            f"CAUTION: LATERAL VEHICLE CUT-IN / CROSSING IN EGO PATH",
            False
        )

    if stop_infra_warn and driver_inattentive:
        return (
            2,
            f"WARNING: {stop_infra_warn} & DRIVER DISTRACTED",
            (0, 80, 255),
            f"INFRASTRUCTURE HAZARD: {stop_infra_warn} - DRIVER LOOK STRAIGHT!",
            False
        )

    if is_drowsy:
        duration = driver_tel.get("closed_duration", 0.0)
        return (
            2,
            f"FATIGUE WARNING: EYES CLOSED ({duration:.1f}s)",
            (0, 120, 255),
            "FATIGUE ALERT: PROLONGED EYE CLOSURE DETECTED - WAKE UP!",
            False
        )

    if is_distracted:
        duration = driver_tel.get("distracted_duration", 0.0)
        return (
            2,
            f"DISTRACTION WARNING: EYES OFF ROAD ({duration:.1f}s)",
            (0, 140, 255),
            "DISTRACTION ALERT: LOOK FORWARD AT THE ROAD!",
            False
        )

    if face_missing:
        duration = driver_tel.get("missing_duration", 0.0)
        return (
            2,
            f"SAFETY ALERT: DRIVER NOT DETECTED ({duration:.1f}s)",
            (0, 120, 255),
            "MONITOR ALERT: DRIVER FACE OCCLUDED OR OUT OF VIEW",
            False
        )

    # LEVEL 1: CAUTION
    if stop_infra_warn:
        return (
            1,
            f"CAUTION: {stop_infra_warn}",
            (0, 215, 255),
            None,
            False
        )

    if is_yawning:
        return (
            1,
            "CAUTION: DRIVER YAWNING (FATIGUE SIGNS)",
            (0, 215, 255),
            None,
            False
        )

    if not is_calibrated:
        return (
            1,
            "SYSTEM INITIALIZING: CALIBRATING DRIVER BASELINE",
            (0, 215, 255),
            None,
            False
        )

    if closest_dist is not None and closest_dist < 15.0:
        return (
            1,
            f"FOLLOWING TRAFFIC ({closest_dist:.1f}m)",
            (0, 220, 240),
            None,
            False
        )

    # LEVEL 0: NORMAL
    return (
        0,
        "ALL SYSTEMS NORMAL - DRIVER ATTENTIVE | ROAD CLEAR",
        (40, 175, 40),
        None,
        False
    )


# Persistent preallocated buffers for zero-allocation dashboard rendering
_fit_buffers = {}
_placeholder_cache = {}
_main_canvas_buf = None


def fit_frame(frame, target_w, target_h):
    """
    Fits an image into (target_w, target_h) preserving original aspect ratio
    and centers it on a dark canvas without stretching, writing directly into a preallocated buffer.
    """
    key = (target_w, target_h)
    if key not in _fit_buffers:
        _fit_buffers[key] = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    buf = _fit_buffers[key]
    buf[:] = (18, 16, 16)

    if frame is None or frame.size == 0:
        return buf

    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        buf[:] = frame
        return buf

    scale = min(target_w / w, target_h / h)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))

    pad_x = (target_w - nw) // 2
    pad_y = (target_h - nh) // 2
    cv2.resize(frame, (nw, nh), dst=buf[pad_y:pad_y + nh, pad_x:pad_x + nw], interpolation=cv2.INTER_LINEAR)
    return buf


def make_placeholder_frame(width, height, title, subtitle):
    """Generates and caches an aesthetic standby placeholder panel for an initializing camera."""
    key = (width, height, title)
    if key in _placeholder_cache:
        return _placeholder_cache[key]

    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:] = (26, 22, 20)

    # Subtle grid lines
    step = 40
    for x in range(0, width, step):
        cv2.line(panel, (x, 0), (x, height), (34, 28, 26), 1)
    for y in range(0, height, step):
        cv2.line(panel, (0, y), (width, y), (34, 28, 26), 1)

    # Bounding box
    cv2.rectangle(panel, (10, 10), (width - 10, height - 10), (60, 50, 45), 2)

    center_y = height // 2
    cv2.putText(panel, title, (max(20, width // 2 - 200), center_y - 15),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 215, 255), 2)
    cv2.putText(panel, subtitle, (max(20, width // 2 - 180), center_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 170, 170), 1)
    _placeholder_cache[key] = panel
    return panel


def render_dashboard(
    road_frame,
    driver_frame,
    driver_tel,
    road_tel,
    view_mode=0,
    audio_enabled=True,
    ui_fps=0.0,
    canvas_w=1600,
    canvas_h=900
):
    """
    Renders the unified ADAS & DMS dual-camera safety dashboard canvas.
    
    Layout Modes:
      0 = Split Screen (Road 62% + Driver 38%) [Default]
      1 = Split Screen Balanced (Road 50% + Driver 50%)
      2 = Picture-in-Picture (Road Full + Driver Inset)
    """
    global _main_canvas_buf
    if _main_canvas_buf is None or _main_canvas_buf.shape != (canvas_h, canvas_w, 3):
        _main_canvas_buf = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas = _main_canvas_buf
    canvas[:] = (20, 18, 18)

    # 1. Threat Fusion Assessment
    level, badge_text, badge_color, banner_text, req_audio = evaluate_threat_fusion(driver_tel, road_tel)

    if req_audio and audio_enabled:
        trigger_critical_audio_alert()

    # Flash effect for Critical level
    now_ts = time.time()
    is_flash_on = int(now_ts * 3.5) % 2 == 0
    if level == 3 and not is_flash_on:
        badge_color = (0, 0, 140)

    # -------------------------------------------------------------
    # 2. Header Bar (y: 0 to 75)
    # -------------------------------------------------------------
    HEADER_H = 75
    cv2.rectangle(canvas, (0, 0), (canvas_w, HEADER_H), (32, 28, 26), -1)
    cv2.line(canvas, (0, HEADER_H), (canvas_w, HEADER_H), (55, 48, 45), 2)

    # Left: Brand & Architecture Info
    cv2.putText(canvas, "TAPS ADAS", (25, 34), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 230, 255), 2)
    cv2.putText(canvas, "Traffic Accident Prevention System | Dual-Camera Safety Fusion",
                (25, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    # Center: Unified Threat Badge
    badge_w = 640
    badge_h = 44
    bx1 = (canvas_w - badge_w) // 2
    by1 = (HEADER_H - badge_h) // 2
    cv2.rectangle(canvas, (bx1, by1), (bx1 + badge_w, by1 + badge_h), badge_color, -1)
    cv2.rectangle(canvas, (bx1, by1), (bx1 + badge_w, by1 + badge_h), (255, 255, 255), 1)

    text_size, _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    tx = bx1 + (badge_w - text_size[0]) // 2
    ty = by1 + (badge_h + text_size[1]) // 2
    cv2.putText(canvas, badge_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Right: Controls & Hotkeys
    mode_names = ["Split 62/38", "Split 50/50", "PiP Inset"]
    mode_str = mode_names[view_mode % len(mode_names)]
    sound_str = "ON" if audio_enabled else "MUTE"
    
    cv2.putText(canvas, f"Layout [V]: {mode_str} | Audio [M]: {sound_str}",
                (canvas_w - 410, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
    cv2.putText(canvas, f"[Q] Quit | [N] Video | [C] Calib | [P] Mesh | FPS: {ui_fps:.0f}",
                (canvas_w - 410, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

    # -------------------------------------------------------------
    # 3. Main Cameras Panel Area (y: 80 to 825)
    # -------------------------------------------------------------
    FOOTER_H = 75
    panel_y1 = HEADER_H + 8
    panel_y2 = canvas_h - FOOTER_H - 8
    panel_h = panel_y2 - panel_y1

    # Ensure valid frames or render standby placeholders
    if road_frame is None:
        road_img = make_placeholder_frame(900, panel_h, "ROAD MONITOR INITIALIZING", "Loading YOLO11 neural tracker & stream...")
    else:
        road_img = road_frame

    if driver_frame is None:
        driver_img = make_placeholder_frame(600, panel_h, "DRIVER MONITOR INITIALIZING", "Connecting In-Cabin Camera & MediaPipe...")
    else:
        driver_img = driver_frame

    # Compute panel border colors based on subsystem status (only highlight red when vehicle is moving)
    ego_is_moving = road_tel.get("ego_is_moving", True)
    road_hazard_active = ego_is_moving and (road_tel.get("collision_warning", False) or (road_tel.get("cut_in_warning") is not None))
    road_border_color = (0, 0, 230) if road_hazard_active else (0, 180, 80)

    driver_alert_active = ego_is_moving and (driver_tel.get("is_drowsy", False) or driver_tel.get("is_distracted", False) or driver_tel.get("face_missing", False))
    driver_border_color = (0, 0, 230) if driver_alert_active else (0, 180, 80)

    # --- VIEW MODE 0: Split Screen Road-Dominant (62% Road / 38% Driver) ---
    if view_mode == 0:
        left_w = int((canvas_w - 30) * 0.62)
        right_w = canvas_w - 30 - left_w

        rx1, rx2 = 12, 12 + left_w
        dx1, dx2 = 18 + left_w, canvas_w - 12

        # Left: Road Camera
        road_fitted = fit_frame(road_img, left_w, panel_h)
        canvas[panel_y1:panel_y2, rx1:rx2] = road_fitted
        cv2.rectangle(canvas, (rx1, panel_y1), (rx2, panel_y2), road_border_color, 2)

        # Road Panel Header Badge
        cv2.rectangle(canvas, (rx1, panel_y1), (rx1 + 320, panel_y1 + 26), (35, 28, 26), -1)
        cv2.rectangle(canvas, (rx1, panel_y1), (rx1 + 320, panel_y1 + 26), road_border_color, 1)
        cv2.putText(canvas, "ROAD CAM | YOLO11 + BYTETRACK", (rx1 + 10, panel_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

        # Right: Driver Camera
        driver_fitted = fit_frame(driver_img, right_w, panel_h)
        canvas[panel_y1:panel_y2, dx1:dx2] = driver_fitted
        cv2.rectangle(canvas, (dx1, panel_y1), (dx2, panel_y2), driver_border_color, 2)

        # Driver Panel Header Badge
        cv2.rectangle(canvas, (dx1, panel_y1), (dx1 + 310, panel_y1 + 26), (35, 28, 26), -1)
        cv2.rectangle(canvas, (dx1, panel_y1), (dx1 + 310, panel_y1 + 26), driver_border_color, 1)
        cv2.putText(canvas, "DRIVER CAM | MEDIAPIPE FACE MESH", (dx1 + 10, panel_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

    # --- VIEW MODE 1: Split Screen Balanced (50% Road / 50% Driver) ---
    elif view_mode == 1:
        half_w = (canvas_w - 30) // 2
        rx1, rx2 = 12, 12 + half_w
        dx1, dx2 = 18 + half_w, canvas_w - 12

        # Left: Road Camera
        road_fitted = fit_frame(road_img, half_w, panel_h)
        canvas[panel_y1:panel_y2, rx1:rx2] = road_fitted
        cv2.rectangle(canvas, (rx1, panel_y1), (rx2, panel_y2), road_border_color, 2)
        cv2.rectangle(canvas, (rx1, panel_y1), (rx1 + 290, panel_y1 + 26), (35, 28, 26), -1)
        cv2.rectangle(canvas, (rx1, panel_y1), (rx1 + 290, panel_y1 + 26), road_border_color, 1)
        cv2.putText(canvas, "ROAD CAM | FORWARD ADAS", (rx1 + 10, panel_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

        # Right: Driver Camera
        driver_fitted = fit_frame(driver_img, half_w, panel_h)
        canvas[panel_y1:panel_y2, dx1:dx2] = driver_fitted
        cv2.rectangle(canvas, (dx1, panel_y1), (dx2, panel_y2), driver_border_color, 2)
        cv2.rectangle(canvas, (dx1, panel_y1), (dx1 + 290, panel_y1 + 26), (35, 28, 26), -1)
        cv2.rectangle(canvas, (dx1, panel_y1), (dx1 + 290, panel_y1 + 26), driver_border_color, 1)
        cv2.putText(canvas, "DRIVER CAM | IN-CABIN DMS", (dx1 + 10, panel_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

    # --- VIEW MODE 2: Picture-in-Picture (PiP) ---
    else:
        full_w = canvas_w - 24
        road_fitted = fit_frame(road_img, full_w, panel_h)
        canvas[panel_y1:panel_y2, 12:12 + full_w] = road_fitted
        cv2.rectangle(canvas, (12, panel_y1), (12 + full_w, panel_y2), road_border_color, 2)

        # Inset Driver Camera in top-right
        inset_w = 400
        inset_h = int(inset_w * 0.75)  # 4:3 ratio
        ix2 = canvas_w - 24
        ix1 = ix2 - inset_w
        iy1 = panel_y1 + 12
        iy2 = iy1 + inset_h

        driver_fitted = fit_frame(driver_img, inset_w, inset_h)
        canvas[iy1:iy2, ix1:ix2] = driver_fitted
        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), driver_border_color, 3)

        cv2.rectangle(canvas, (ix1, iy1), (ix1 + 180, iy1 + 24), (35, 28, 26), -1)
        cv2.rectangle(canvas, (ix1, iy1), (ix1 + 180, iy1 + 24), driver_border_color, 1)
        cv2.putText(canvas, "DRIVER CAM (PiP)", (ix1 + 8, iy1 + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    # -------------------------------------------------------------
    # 4. Dynamic Urgent Central Alert Banner (Levels 2 and 3)
    # -------------------------------------------------------------
    if banner_text and (level >= 2):
        banner_h = 48
        by = panel_y2 - banner_h - 12
        bw = canvas_w - 60
        bx = 30
        
        banner_bg = (0, 0, 220) if level == 3 else (0, 100, 240)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + banner_h), banner_bg, -1)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + banner_h), (255, 255, 255), 2)

        banner_size, _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        btx = bx + (bw - banner_size[0]) // 2
        bty = by + (banner_h + banner_size[1]) // 2
        cv2.putText(canvas, banner_text, (btx, bty), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

    # -------------------------------------------------------------
    # 5. Footer Telemetry Bar (y: canvas_h - FOOTER_H to canvas_h)
    # -------------------------------------------------------------
    fy1 = canvas_h - FOOTER_H
    cv2.rectangle(canvas, (0, fy1), (canvas_w, canvas_h), (28, 24, 22), -1)
    cv2.line(canvas, (0, fy1), (canvas_w, fy1), (55, 48, 45), 2)
    cv2.line(canvas, (canvas_w // 2, fy1 + 6), (canvas_w // 2, canvas_h - 6), (55, 48, 45), 1)

    # Left Footer: Road Telemetry
    r_stat = road_tel.get("status", "SCANNING")
    r_obj = road_tel.get("tracked_count", 0)
    r_fps = road_tel.get("fps", 0.0)
    c_dist = road_tel.get("closest_distance")
    c_ttc = road_tel.get("closest_ttc")
    motion_tag = " [Ego: MOVING]" if road_tel.get("ego_is_moving", True) else " [Ego: STOPPED]"

    dist_str = f"{c_dist:.1f}m" if c_dist is not None else "--"
    ttc_str = f"{c_ttc:.1f}s" if c_ttc is not None else "--"
    boost_str = " | SENSITIVITY: BOOSTED" if road_tel.get("driver_inattentive_boost", False) else ""

    cv2.putText(canvas, f"ROAD STATUS: {r_stat}{motion_tag}{boost_str}",
                (25, fy1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2)
    cv2.putText(canvas, f"Targets Tracked: {r_obj} | Closest Lead: {dist_str} | Min TTC: {ttc_str} | FPS: {r_fps:.1f}",
                (25, fy1 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 190), 1)

    # Right Footer: Driver Telemetry
    d_stat = driver_tel.get("status", "SCANNING")
    d_ear = driver_tel.get("ear", 0.0)
    d_pitch = driver_tel.get("rel_pitch", 0.0)
    d_yaw = driver_tel.get("rel_yaw", 0.0)
    d_gaze = driver_tel.get("gaze", "CENTER")
    d_yawns = driver_tel.get("yawn_count", 0)
    d_fps = driver_tel.get("fps", 0.0)

    mid_x = canvas_w // 2 + 25
    cv2.putText(canvas, f"DRIVER STATUS: {d_stat} | Gaze: {d_gaze} | Yawns: {d_yawns}",
                (mid_x, fy1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2)
    cv2.putText(canvas, f"EAR: {d_ear:.2f} | Pitch: {d_pitch:+.0f} deg | Yaw: {d_yaw:+.0f} deg | FPS: {d_fps:.1f}",
                (mid_x, fy1 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 190), 1)

    return canvas
