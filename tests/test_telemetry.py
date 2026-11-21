"""Unit tests for telemetry domain models and IPC serialization."""

from __future__ import annotations

import unittest

from taps.models.telemetry import (
    DriverTelemetry,
    RoadTelemetry,
    ViewMode,
)


class TestTelemetryModels(unittest.TestCase):
    def test_driver_telemetry_roundtrip_and_inattention(self) -> None:
        tel = DriverTelemetry(
            calibrated=True,
            status="DISTRACTED",
            is_distracted=True,
            distracted_duration=2.1,
            ear=0.25,
            mar=0.18,
            rel_pitch=-5.0,
            rel_yaw=28.0,
            gaze="LEFT",
            fps=29.8,
        )
        self.assertTrue(tel.is_inattentive)

        payload = tel.to_dict()
        restored = DriverTelemetry.from_dict(payload)
        self.assertEqual(tel, restored)
        self.assertTrue(restored.is_inattentive)

    def test_driver_telemetry_defaults_from_empty_dict(self) -> None:
        restored = DriverTelemetry.from_dict({})
        self.assertFalse(restored.calibrated)
        self.assertFalse(restored.is_inattentive)
        self.assertEqual(restored.status, "SEARCHING")

    def test_road_telemetry_roundtrip(self) -> None:
        tel = RoadTelemetry(
            status="COLLISION RISK",
            collision_warning=True,
            cut_in_warning=None,
            stop_infra_warning="RED LIGHT AHEAD (14.2m)",
            tracked_count=4,
            closest_distance=9.5,
            closest_ttc=1.8,
            ego_is_moving=True,
            driver_inattentive_boost=True,
            fps=30.0,
        )
        restored = RoadTelemetry.from_dict(tel.to_dict())
        self.assertEqual(tel, restored)

    def test_view_mode_labels(self) -> None:
        self.assertEqual(ViewMode.SPLIT_62_38.label, "Split 62/38")
        self.assertEqual(ViewMode.SPLIT_50_50.label, "Split 50/50")
        self.assertEqual(ViewMode.PIP_INSET.label, "PiP Inset")


if __name__ == "__main__":
    unittest.main()
