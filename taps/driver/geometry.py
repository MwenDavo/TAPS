"""Facial geometry calculations for EAR, MAR, iris gaze, and 3D head pose."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any
import cv2
import numpy as np


class FacialGeometryAnalyzer:
    """Computes geometric features from MediaPipe 478 facial landmarks."""

    @staticmethod
    def calculate_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    @classmethod
    def compute_ear(
        cls,
        eye_indices: Sequence[int],
        landmarks: Sequence[Any],
        width: int,
        height: int,
    ) -> float:
        """Calculates the Eye Aspect Ratio (EAR) for a 6-point eye contour."""
        pts = [(landmarks[i].x * width, landmarks[i].y * height) for i in eye_indices]
        v1 = cls.calculate_distance(pts[1], pts[5])
        v2 = cls.calculate_distance(pts[2], pts[4])
        h = cls.calculate_distance(pts[0], pts[3])
        if h == 0.0:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    @classmethod
    def compute_mar(
        cls,
        landmarks: Sequence[Any],
        width: int,
        height: int,
    ) -> float:
        """Calculates the Mouth Aspect Ratio (MAR) from inner lip landmarks."""
        def pt(idx: int) -> tuple[float, float]:
            return (landmarks[idx].x * width, landmarks[idx].y * height)

        v1 = cls.calculate_distance(pt(13), pt(14))
        v2 = cls.calculate_distance(pt(82), pt(87))
        v3 = cls.calculate_distance(pt(312), pt(317))
        h = cls.calculate_distance(pt(78), pt(308))
        if h < 1.0:
            return 0.0
        return (v1 + v2 + v3) / (3.0 * h)

    @staticmethod
    def compute_gaze_ratio(
        eye_points: Sequence[int],
        landmarks: Sequence[Any],
        frame_w: int,
        frame_h: int,
    ) -> float:
        """
        Projects the iris center onto the anatomical outer-to-inner eye axis
        for roll-invariant horizontal gaze estimation in [0.0, 1.0].
        """
        outer_x = landmarks[eye_points[0]].x * frame_w
        outer_y = landmarks[eye_points[0]].y * frame_h
        inner_x = landmarks[eye_points[1]].x * frame_w
        inner_y = landmarks[eye_points[1]].y * frame_h
        iris_x = landmarks[eye_points[4]].x * frame_w
        iris_y = landmarks[eye_points[4]].y * frame_h

        hx, hy = inner_x - outer_x, inner_y - outer_y
        h_len_sq = hx * hx + hy * hy
        if h_len_sq >= 1.0:
            horiz_ratio = ((iris_x - outer_x) * hx + (iris_y - outer_y) * hy) / h_len_sq
            return max(0.0, min(1.0, horiz_ratio))
        return 0.5

    @staticmethod
    def compute_head_pose_from_matrix(
        transformation_matrix: np.ndarray,
    ) -> tuple[float, float, float]:
        """Extracts Euler angles (Pitch, Yaw, Roll in degrees) from the 4x4 facial matrix."""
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

    @staticmethod
    def compute_head_pose_fallback(
        landmarks: Sequence[Any],
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float, float]:
        """Fallback 6-point solvePnP head pose estimation."""
        image_points = np.array(
            [
                (landmarks[1].x * frame_w, landmarks[1].y * frame_h),
                (landmarks[152].x * frame_w, landmarks[152].y * frame_h),
                (landmarks[33].x * frame_w, landmarks[33].y * frame_h),
                (landmarks[263].x * frame_w, landmarks[263].y * frame_h),
                (landmarks[61].x * frame_w, landmarks[61].y * frame_h),
                (landmarks[291].x * frame_w, landmarks[291].y * frame_h),
            ],
            dtype=np.float64,
        )

        model_points = np.array(
            [
                (0.0, 0.0, 0.0),
                (0.0, -330.0, -65.0),
                (-225.0, 170.0, -135.0),
                (225.0, 170.0, -135.0),
                (-150.0, -150.0, -125.0),
                (150.0, -150.0, -125.0),
            ],
            dtype=np.float64,
        )

        focal_length = float(frame_w)
        center = (frame_w / 2.0, frame_h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        _, rotation_vector, _ = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        rmat, _ = cv2.Rodrigues(rotation_vector)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        return float(angles[0]), float(angles[1]), float(angles[2])
