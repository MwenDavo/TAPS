"""Configuration dataclasses and constants for TAPS subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

TRAFFIC_LIGHT_CLASS_ID = 9
STOP_SIGN_CLASS_ID = 11


@dataclass(frozen=True)
class DMSConfig:
    """Configuration parameters for the in-cabin driver monitor."""

    model_asset_path: str = "weights/face_landmarker.task"
    num_faces: int = 1
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    calibration_duration_s: float = 3.0
    ear_drop_ratio: float = 0.72
    fallback_ear_threshold: float = 0.20
    mar_yawn_threshold: float = 0.60
    yawn_time_threshold_s: float = 1.8
    drowsy_time_threshold_s: float = 1.2
    distracted_time_threshold_s: float = 1.5
    face_missing_threshold_s: float = 1.5

    yaw_deviation_threshold_deg: float = 25.0
    pitch_down_deviation_deg: float = -16.0
    gaze_deviation_threshold: float = 0.12
    ema_alpha: float = 0.35

    right_eye_indices: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
    left_eye_indices: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
    inner_lip_indices: tuple[int, ...] = (78, 82, 13, 312, 308, 317, 14, 87)
    left_gaze_indices: tuple[int, ...] = (33, 133, 159, 145, 468)
    right_gaze_indices: tuple[int, ...] = (263, 362, 386, 374, 473)
    iris_center_indices: tuple[int, ...] = (468, 473)

    mediapipe_infer_width: int = 480
    ipc_max_width: int = 640
    ipc_max_height: int = 480
    default_fps: float = 30.0


@dataclass(frozen=True)
class RoadConfig:
    """Configuration parameters for forward road perception."""

    target_classes: dict[int, str] = field(
        default_factory=lambda: {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            TRAFFIC_LIGHT_CLASS_ID: "traffic light",
            STOP_SIGN_CLASS_ID: "stop sign",
        }
    )

    collision_hazard_classes: set[int] = field(
        default_factory=lambda: {0, 1, 2, 3, 5, 7}
    )

    real_heights: dict[int, float] = field(
        default_factory=lambda: {
            0: 1.70,
            1: 1.10,
            2: 1.50,
            3: 1.20,
            5: 3.20,
            7: 3.00,
            TRAFFIC_LIGHT_CLASS_ID: 1.00,
            STOP_SIGN_CLASS_ID: 0.75,
        }
    )

    real_widths: dict[int, float] = field(
        default_factory=lambda: {
            0: 0.50,
            1: 0.60,
            2: 1.80,
            3: 0.80,
            5: 2.55,
            7: 2.50,
            TRAFFIC_LIGHT_CLASS_ID: 0.35,
            STOP_SIGN_CLASS_ID: 0.75,
        }
    )

    class_colors: dict[int, tuple[int, int, int]] = field(
        default_factory=lambda: {
            0: (255, 178, 50),
            1: (255, 215, 0),
            2: (0, 255, 127),
            3: (0, 215, 255),
            5: (255, 105, 180),
            7: (238, 130, 238),
            TRAFFIC_LIGHT_CLASS_ID: (0, 255, 255),
            STOP_SIGN_CLASS_ID: (50, 100, 255),
        }
    )

    conf_threshold: float = 0.40
    iou_threshold: float = 0.50
    tracker_config: str = "bytetrack.yaml"
    gpu_infer_imgsz: int = 640
    cpu_infer_imgsz: int = 480

    ema_alpha_pos: float = 0.45
    ema_alpha_size: float = 0.20
    ema_alpha_dist: float = 0.22
    ema_alpha_speed: float = 0.20
    ema_alpha_vel: float = 0.22

    prediction_horizon_s: float = 1.0
    normal_ttc_threshold_s: float = 2.4
    boosted_ttc_threshold_s: float = 3.2
    normal_collision_dist_m: float = 20.0
    boosted_collision_dist_m: float = 28.0
    cut_in_max_dist_m: float = 18.0
    red_light_warn_dist_m: float = 30.0
    stop_sign_warn_dist_m: float = 25.0
    stale_track_timeout_s: float = 2.0

    ego_flow_moving_threshold: float = 0.6
    max_process_width: int = 1280
    max_process_height: int = 720
    default_fps: float = 30.0


EGO_GRID_POINTS: np.ndarray = np.array(
    [
        [[float(x), float(y)]]
        for x in np.linspace(15, 85, 5)
        for y in np.linspace(10, 50, 4)
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class DashboardConfig:
    """Configuration parameters for the dashboard window and compositor."""

    window_name: str = "TAPS - ADAS Unified Safety Dashboard"
    canvas_width: int = 1600
    canvas_height: int = 900
    header_height: int = 75
    footer_height: int = 75
    target_ui_fps: float = 60.0
    audio_cooldown_s: float = 2.0
