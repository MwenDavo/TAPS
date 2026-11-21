"""TAPS: Traffic Accident Prevention System."""

from taps.app import TAPSApplication, main
from taps.config import DashboardConfig, DMSConfig, RoadConfig
from taps.driver import DriverMonitor, run_driver_monitor
from taps.fusion import ThreatFusionEvaluator
from taps.models import (
    DriverTelemetry,
    LandmarkDrawMode,
    RoadTelemetry,
    ThreatAssessment,
    ThreatLevel,
    ViewMode,
)
from taps.road import RoadMonitor, run_road_monitor
from taps.ui import AudioAlertService, DashboardRenderer

__version__ = "0.1.0"
__author__ = "David Gillig"

__all__ = [
    "TAPSApplication",
    "main",
    "DMSConfig",
    "RoadConfig",
    "DashboardConfig",
    "DriverTelemetry",
    "RoadTelemetry",
    "ThreatAssessment",
    "ThreatLevel",
    "ViewMode",
    "LandmarkDrawMode",
    "DriverMonitor",
    "run_driver_monitor",
    "RoadMonitor",
    "run_road_monitor",
    "ThreatFusionEvaluator",
    "AudioAlertService",
    "DashboardRenderer",
]
