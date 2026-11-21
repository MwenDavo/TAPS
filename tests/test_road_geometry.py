"""Unit tests for road lane geometry, monocular distance, and traffic light classification."""

from __future__ import annotations

import unittest
import cv2
import numpy as np

from taps.config.settings import RoadConfig
from taps.road.geometry import RoadGeometry
from taps.road.odometry import VisualOdometry


class TestRoadGeometryAndOdometry(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RoadConfig()
        self.geometry = RoadGeometry(self.config)

    def test_ego_lane_polygon_inclusion(self) -> None:
        poly = self.geometry.get_ego_lane_polygon(1280, 720)
        # Center of ego lane near bottom should be inside
        self.assertTrue(self.geometry.is_point_in_polygon((640.0, 620.0), poly))
        # Far left opposing lane should be outside
        self.assertFalse(self.geometry.is_point_in_polygon((150.0, 620.0), poly))

    def test_hybrid_distance_decreases_with_larger_box(self) -> None:
        far_dist = self.geometry.estimate_hybrid_distance(
            cls_id=2, x1=600, y1=360, x2=640, y2=395, frame_w=1280, frame_h=720, focal_length=1024.0
        )
        near_dist = self.geometry.estimate_hybrid_distance(
            cls_id=2, x1=520, y1=320, x2=760, y2=520, frame_w=1280, frame_h=720, focal_length=1024.0
        )
        self.assertGreater(far_dist, near_dist)

    def test_traffic_light_color_classification(self) -> None:
        frame = np.zeros((120, 60, 3), dtype=np.uint8)
        # Paint bright red circle in top third (BGR: 0, 0, 255 -> HSV Red)
        cv2.circle(frame, (30, 25), 10, (0, 0, 255), -1)
        state = self.geometry.classify_traffic_light_color(frame, 10, 5, 50, 115)
        self.assertEqual(state, "RED")

        # Paint bright green circle in bottom third (BGR: 0, 255, 0 -> HSV Green)
        frame[:] = 0
        cv2.circle(frame, (30, 90), 10, (0, 255, 0), -1)
        state = self.geometry.classify_traffic_light_color(frame, 10, 5, 50, 115)
        self.assertEqual(state, "GRN")

    def test_visual_odometry_stationary_on_static_frames(self) -> None:
        odometry = VisualOdometry(self.config)
        static_frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
        self.assertFalse(odometry.update(static_frame))
        self.assertFalse(odometry.update(static_frame))


if __name__ == "__main__":
    unittest.main()
