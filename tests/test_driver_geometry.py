"""Unit tests for driver facial geometry and baseline calibration."""

from __future__ import annotations

from dataclasses import dataclass
import unittest
import numpy as np

from taps.config.settings import DMSConfig
from taps.driver.calibration import DriverCalibrator
from taps.driver.geometry import FacialGeometryAnalyzer


@dataclass
class _MockLandmark:
    x: float
    y: float


class TestDriverGeometryAndCalibration(unittest.TestCase):
    def test_ear_calculation(self) -> None:
        landmarks = [_MockLandmark(0.0, 0.0) for _ in range(10)]
        # Eye corners at (0, 0) and (10, 0) -> horizontal width = 10
        landmarks[0] = _MockLandmark(0.0, 0.0)
        landmarks[3] = _MockLandmark(0.10, 0.0)
        # Vertical pairs separated by 3px in a 100x100 frame
        landmarks[1] = _MockLandmark(0.03, 0.0)
        landmarks[5] = _MockLandmark(0.03, 0.03)
        landmarks[2] = _MockLandmark(0.07, 0.0)
        landmarks[4] = _MockLandmark(0.07, 0.03)

        ear = FacialGeometryAnalyzer.compute_ear([0, 1, 2, 3, 4, 5], landmarks, 100, 100)
        self.assertAlmostEqual(ear, 0.30, places=3)

    def test_gaze_ratio_center_and_bounds(self) -> None:
        landmarks = [_MockLandmark(0.0, 0.0) for _ in range(5)]
        landmarks[0] = _MockLandmark(0.20, 0.50)  # outer corner
        landmarks[1] = _MockLandmark(0.40, 0.50)  # inner corner
        landmarks[4] = _MockLandmark(0.30, 0.50)  # iris center at midpoint

        ratio = FacialGeometryAnalyzer.compute_gaze_ratio([0, 1, 2, 3, 4], landmarks, 100, 100)
        self.assertAlmostEqual(ratio, 0.50, places=3)

    def test_head_pose_identity_matrix(self) -> None:
        identity = np.eye(4, dtype=np.float64)
        pitch, yaw, roll = FacialGeometryAnalyzer.compute_head_pose_from_matrix(identity)
        self.assertAlmostEqual(pitch, 0.0, places=4)
        self.assertAlmostEqual(yaw, 0.0, places=4)
        self.assertAlmostEqual(roll, 0.0, places=4)

    def test_calibrator_converges_after_duration(self) -> None:
        cfg = DMSConfig(calibration_duration_s=2.0, ear_drop_ratio=0.72)
        calibrator = DriverCalibrator(cfg)

        for step in range(6):
            calibrator.update(
                now=float(step) * 0.5,
                raw_ear=0.30,
                raw_mar=0.10,
                raw_pitch=2.0,
                raw_yaw=-1.5,
                raw_roll=0.5,
                smoothed_gaze_h=0.51,
            )

        self.assertTrue(calibrator.is_calibrated)
        self.assertAlmostEqual(calibrator.baseline.ear_threshold, 0.30 * 0.72, places=3)
        self.assertAlmostEqual(calibrator.baseline.pitch, 2.0, places=3)
        self.assertAlmostEqual(calibrator.baseline.yaw, -1.5, places=3)


if __name__ == "__main__":
    unittest.main()
