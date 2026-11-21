"""Unit tests for cross-camera ADAS threat fusion evaluation."""

from __future__ import annotations

import unittest

from taps.fusion.evaluator import ThreatFusionEvaluator
from taps.models.telemetry import (
    DriverTelemetry,
    RoadTelemetry,
    ThreatLevel,
)


class TestThreatFusionEvaluator(unittest.TestCase):
    def test_normal_state_when_attentive_and_road_clear(self) -> None:
        driver = DriverTelemetry(calibrated=True, status="ATTENTIVE")
        road = RoadTelemetry(
            status="LANE CLEAR",
            ego_is_moving=True,
            closest_distance=35.0,
        )
        result = ThreatFusionEvaluator.evaluate(driver, road)
        self.assertEqual(result.level, ThreatLevel.NORMAL)
        self.assertIsNone(result.banner_text)
        self.assertFalse(result.requires_audio)

    def test_stopped_vehicle_suppresses_collision_and_driver_alerts(self) -> None:
        driver = DriverTelemetry(
            calibrated=True,
            status="DISTRACTED",
            is_distracted=True,
            distracted_duration=3.0,
        )
        road = RoadTelemetry(
            status="STOPPED IN TRAFFIC",
            collision_warning=True,
            closest_distance=4.2,
            ego_is_moving=False,
        )
        result = ThreatFusionEvaluator.evaluate(driver, road)
        self.assertEqual(result.level, ThreatLevel.NORMAL)
        self.assertIn("VEHICLE STOPPED", result.badge_text)
        self.assertFalse(result.requires_audio)

    def test_caution_level_on_yawning_or_close_following(self) -> None:
        driver = DriverTelemetry(
            calibrated=True,
            status="YAWNING",
            is_yawning=True,
        )
        road = RoadTelemetry(ego_is_moving=True)
        result = ThreatFusionEvaluator.evaluate(driver, road)
        self.assertEqual(result.level, ThreatLevel.CAUTION)
        self.assertFalse(result.requires_audio)

    def test_warning_level_on_single_subsystem_hazard_without_audio(self) -> None:
        driver = DriverTelemetry(calibrated=True, status="ATTENTIVE")
        road = RoadTelemetry(
            collision_warning=True,
            closest_distance=11.0,
            ego_is_moving=True,
        )
        result = ThreatFusionEvaluator.evaluate(driver, road)
        self.assertEqual(result.level, ThreatLevel.WARNING)
        self.assertIsNotNone(result.banner_text)
        self.assertFalse(result.requires_audio)

    def test_critical_level_and_audio_when_road_hazard_and_driver_inattentive(self) -> None:
        driver = DriverTelemetry(
            calibrated=True,
            status="DROWSY",
            is_drowsy=True,
            closed_duration=1.6,
        )
        road = RoadTelemetry(
            collision_warning=True,
            closest_distance=8.5,
            ego_is_moving=True,
        )
        result = ThreatFusionEvaluator.evaluate(driver, road)
        self.assertEqual(result.level, ThreatLevel.CRITICAL)
        self.assertTrue(result.requires_audio)
        self.assertIsNotNone(result.banner_text)


if __name__ == "__main__":
    unittest.main()
