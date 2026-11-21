"""Road geometry utilities: ego-lane polygon, monocular distance, and traffic light state."""

from __future__ import annotations

import cv2
import numpy as np

from taps.config.settings import RoadConfig


class RoadGeometry:
    """Geometric and color-space analysis for forward road perception."""

    def __init__(self, config: RoadConfig) -> None:
        self._config = config

    @staticmethod
    def get_ego_lane_polygon(frame_w: int, frame_h: int) -> np.ndarray:
        """Returns a perspective trapezoid representing the ego driving lane."""
        top_y = int(frame_h * 0.52)
        bottom_y = int(frame_h * 0.96)
        top_left_x = int(frame_w * 0.45)
        top_right_x = int(frame_w * 0.56)
        bottom_left_x = int(frame_w * 0.28)
        bottom_right_x = int(frame_w * 0.76)

        return np.array(
            [
                [bottom_left_x, bottom_y],
                [top_left_x, top_y],
                [top_right_x, top_y],
                [bottom_right_x, bottom_y],
            ],
            dtype=np.int32,
        )

    @staticmethod
    def is_point_in_polygon(point: tuple[float, float], polygon: np.ndarray) -> bool:
        return (
            cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False)
            >= 0
        )

    @staticmethod
    def draw_ego_lane_overlay(
        frame: np.ndarray,
        lane_poly: np.ndarray,
        driver_inattentive: bool,
    ) -> None:
        frame_h, frame_w = frame.shape[:2]
        rx, ry, rw, rh = cv2.boundingRect(lane_poly)
        rx1, ry1 = max(0, rx), max(0, ry)
        rx2, ry2 = min(frame_w, rx + rw), min(frame_h, ry + rh)

        roi = frame[ry1:ry2, rx1:rx2]
        roi_overlay = roi.copy()
        lane_poly_roi = lane_poly - np.array([rx1, ry1])
        lane_color = (0, 100, 240) if driver_inattentive else (0, 180, 80)

        cv2.fillPoly(roi_overlay, [lane_poly_roi], lane_color)
        cv2.addWeighted(roi_overlay, 0.12, roi, 0.88, 0, roi)
        cv2.polylines(
            frame, [lane_poly], isClosed=True, color=(0, 200, 100), thickness=2
        )

    def estimate_hybrid_distance(
        self,
        cls_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_w: int,
        frame_h: int,
        focal_length: float,
    ) -> float:
        """
        Estimates object distance (in meters) using a hybrid height + width pinhole model.
        Falls back to the minimum estimate when the box is vertically clipped at the frame edge.
        """
        box_w = max(1.0, float(x2 - x1))
        box_h = max(1.0, float(y2 - y1))

        real_h = self._config.real_heights.get(cls_id, 1.50)
        real_w = self._config.real_widths.get(cls_id, 1.80)

        dist_from_h = (focal_length * real_h) / box_h
        dist_from_w = (focal_length * real_w) / box_w

        vertically_clipped = (y2 >= int(frame_h * 0.96)) or (y1 <= int(frame_h * 0.03))
        if vertically_clipped:
            return min(dist_from_h, dist_from_w)

        return 0.65 * dist_from_h + 0.35 * dist_from_w

    @staticmethod
    def classify_traffic_light_color(
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> str | None:
        """Classifies traffic light state (RED, YLW, GRN) using zoned HSV masks."""
        roi = frame[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
        if roi.size == 0 or roi.shape[0] < 6 or roi.shape[1] < 4:
            return None

        rh, rw = roi.shape[:2]
        pad_x = int(rw * 0.18)
        pad_y = int(rh * 0.08)
        inner = roi[pad_y : max(pad_y + 1, rh - pad_y), pad_x : max(pad_x + 1, rw - pad_x)]
        if inner.size == 0 or inner.shape[0] < 3 or inner.shape[1] < 2:
            inner = roi

        ih, iw = inner.shape[:2]
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)

        red_mask = cv2.inRange(hsv, (0, 120, 150), (10, 255, 255)) | cv2.inRange(
            hsv, (165, 120, 150), (180, 255, 255)
        )
        yellow_mask = cv2.inRange(hsv, (15, 120, 160), (35, 255, 255))
        green_mask = cv2.inRange(hsv, (40, 100, 140), (95, 255, 255))

        t1 = max(1, ih // 3)
        t2 = max(t1 + 1, (2 * ih) // 3)
        red_score = (
            cv2.countNonZero(red_mask[:t2, :]) * 1.25
            + cv2.countNonZero(red_mask[t2:, :]) * 0.4
        )
        yellow_score = (
            cv2.countNonZero(yellow_mask[max(0, ih // 5) : min(ih, (4 * ih) // 5), :])
            * 1.15
        )
        green_score = (
            cv2.countNonZero(green_mask[t1:, :]) * 1.25
            + cv2.countNonZero(green_mask[:t1, :]) * 0.4
        )

        max_score = max(red_score, yellow_score, green_score)
        min_threshold = max(3.0, float(ih * iw) * 0.035)
        if max_score < min_threshold:
            return None

        if max_score == red_score:
            return "RED"
        if max_score == yellow_score:
            return "YLW"
        return "GRN"
