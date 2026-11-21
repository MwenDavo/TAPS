"""Domain models, enumerations, and telemetry schemas for cross-process ADAS fusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any


class ThreatLevel(IntEnum):
    """Cross-camera threat severity levels."""

    NORMAL = 0
    CAUTION = 1
    WARNING = 2
    CRITICAL = 3


class ViewMode(IntEnum):
    """Dashboard camera layout modes."""

    SPLIT_62_38 = 0
    SPLIT_50_50 = 1
    PIP_INSET = 2

    @property
    def label(self) -> str:
        labels = {
            ViewMode.SPLIT_62_38: "Split 62/38",
            ViewMode.SPLIT_50_50: "Split 50/50",
            ViewMode.PIP_INSET: "PiP Inset",
        }
        return labels.get(self, "Split 62/38")

    @property
    def full_name(self) -> str:
        names = {
            ViewMode.SPLIT_62_38: "Split Screen 62/38",
            ViewMode.SPLIT_50_50: "Split Screen Balanced 50/50",
            ViewMode.PIP_INSET: "Picture-in-Picture",
        }
        return names.get(self, "Split Screen 62/38")


class LandmarkDrawMode(IntEnum):
    """Facial landmark overlay rendering modes."""

    FULL_MESH = 0
    KEY_CONTOURS = 1
    OFF = 2


@dataclass
class DriverBaseline:
    """Calibrated neutral driver posture and EAR threshold."""

    ear_threshold: float = 0.20
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    gaze_h: float = 0.50


@dataclass
class DriverTelemetry:
    """Telemetry snapshot produced by the in-cabin driver monitor."""

    calibrated: bool = False
    status: str = "SEARCHING"
    is_drowsy: bool = False
    is_distracted: bool = False
    is_yawning: bool = False
    face_missing: bool = False
    closed_duration: float = 0.0
    distracted_duration: float = 0.0
    missing_duration: float = 0.0
    yawn_count: int = 0
    ear: float = 0.0
    mar: float = 0.0
    rel_pitch: float = 0.0
    rel_yaw: float = 0.0
    gaze: str = "CENTER"
    fps: float = 0.0

    @property
    def is_inattentive(self) -> bool:
        return self.is_drowsy or self.is_distracted or self.face_missing

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DriverTelemetry:
        if not data:
            return cls()
        return cls(
            calibrated=bool(data.get("calibrated", False)),
            status=str(data.get("status", "SEARCHING")),
            is_drowsy=bool(data.get("is_drowsy", False)),
            is_distracted=bool(data.get("is_distracted", False)),
            is_yawning=bool(data.get("is_yawning", False)),
            face_missing=bool(data.get("face_missing", False)),
            closed_duration=float(data.get("closed_duration", 0.0)),
            distracted_duration=float(data.get("distracted_duration", 0.0)),
            missing_duration=float(data.get("missing_duration", 0.0)),
            yawn_count=int(data.get("yawn_count", 0)),
            ear=float(data.get("ear", 0.0)),
            mar=float(data.get("mar", 0.0)),
            rel_pitch=float(data.get("rel_pitch", 0.0)),
            rel_yaw=float(data.get("rel_yaw", 0.0)),
            gaze=str(data.get("gaze", "CENTER")),
            fps=float(data.get("fps", 0.0)),
        )


@dataclass
class RoadTelemetry:
    """Telemetry snapshot produced by the forward road monitor."""

    status: str = "SCANNING"
    collision_warning: bool = False
    cut_in_warning: str | None = None
    stop_infra_warning: str | None = None
    tracked_count: int = 0
    closest_distance: float | None = None
    closest_ttc: float | None = None
    ego_is_moving: bool = True
    driver_inattentive_boost: bool = False
    fps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RoadTelemetry:
        if not data:
            return cls()
        closest_dist = data.get("closest_distance")
        closest_ttc = data.get("closest_ttc")
        return cls(
            status=str(data.get("status", "SCANNING")),
            collision_warning=bool(data.get("collision_warning", False)),
            cut_in_warning=data.get("cut_in_warning"),
            stop_infra_warning=data.get("stop_infra_warning"),
            tracked_count=int(data.get("tracked_count", 0)),
            closest_distance=float(closest_dist) if closest_dist is not None else None,
            closest_ttc=float(closest_ttc) if closest_ttc is not None else None,
            ego_is_moving=bool(data.get("ego_is_moving", True)),
            driver_inattentive_boost=bool(data.get("driver_inattentive_boost", False)),
            fps=float(data.get("fps", 0.0)),
        )


@dataclass(frozen=True)
class ThreatAssessment:
    """Result of cross-camera threat evaluation."""

    level: ThreatLevel
    badge_text: str
    badge_color: tuple[int, int, int]
    banner_text: str | None
    requires_audio: bool


@dataclass
class TrackState:
    """Temporal kinematics state for a tracked road object."""

    scx: float
    scy: float
    sw: float
    sh: float
    dist: float
    speed: float
    closing_frames: int
    hazard_frames: int
    cutin_frames: int
    cx: float
    cy: float
    vx: float
    vy: float
    time: float


@dataclass
class VisualObject:
    """Renderable road detection bounding box and trajectory projection."""

    x1: int
    y1: int
    x2: int
    y2: int
    box_color: tuple[int, int, int]
    thickness: int
    label: str
    is_collision_hazard: bool
    will_enter_path: bool
    bottom_cx: float
    bottom_cy: float
    pred_cx: float
    pred_cy: float
    vx: float
    vy: float
