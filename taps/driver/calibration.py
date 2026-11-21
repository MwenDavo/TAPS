"""Driver baseline calibration manager."""

from __future__ import annotations

import cv2
import numpy as np

from taps.config.settings import DMSConfig
from taps.models.telemetry import DriverBaseline


class DriverCalibrator:
    """
    Collects neutral driver posture, gaze, and open-eye EAR samples
    to compute a personalized monitoring baseline.
    """

    def __init__(self, config: DMSConfig) -> None:
        self._config = config
        self.is_calibrated: bool = False
        self.baseline = DriverBaseline(
            ear_threshold=config.fallback_ear_threshold,
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            gaze_h=0.50,
        )
        self._start_time: float | None = None
        self._samples_ear: list[float] = []
        self._samples_pitch: list[float] = []
        self._samples_yaw: list[float] = []
        self._samples_roll: list[float] = []
        self._samples_gaze_h: list[float] = []

    def reset(self) -> None:
        self.is_calibrated = False
        self._start_time = None
        self._samples_ear.clear()
        self._samples_pitch.clear()
        self._samples_yaw.clear()
        self._samples_roll.clear()
        self._samples_gaze_h.clear()

    def update(
        self,
        now: float,
        raw_ear: float,
        raw_mar: float,
        raw_pitch: float,
        raw_yaw: float,
        raw_roll: float,
        smoothed_gaze_h: float,
    ) -> float:
        if self._start_time is None:
            self._start_time = now

        elapsed = now - self._start_time
        progress = min(1.0, elapsed / self._config.calibration_duration_s)

        if raw_ear > 0.15 and raw_mar < 0.45:
            self._samples_ear.append(raw_ear)
            self._samples_pitch.append(raw_pitch)
            self._samples_yaw.append(raw_yaw)
            self._samples_roll.append(raw_roll)
            self._samples_gaze_h.append(smoothed_gaze_h)

        if elapsed >= self._config.calibration_duration_s and len(self._samples_ear) >= 5:
            baseline_ear = float(np.median(self._samples_ear))
            ear_threshold = max(0.15, min(0.26, baseline_ear * self._config.ear_drop_ratio))
            self.baseline = DriverBaseline(
                ear_threshold=ear_threshold,
                pitch=float(np.median(self._samples_pitch)),
                yaw=float(np.median(self._samples_yaw)),
                roll=float(np.median(self._samples_roll)),
                gaze_h=float(np.median(self._samples_gaze_h)),
            )
            self.is_calibrated = True

        return progress

    @staticmethod
    def draw_overlay(frame: np.ndarray, progress: float) -> None:
        frame_h, frame_w = frame.shape[:2]
        bar_w = int(frame_w * 0.6)
        bar_x = (frame_w - bar_w) // 2
        bar_y = frame_h // 2 + 40

        cv2.putText(
            frame,
            "CALIBRATING: LOOK STRAIGHT AT ROAD",
            (max(20, bar_x - 30), bar_y - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_w, bar_y + 24),
            (255, 255, 255),
            2,
        )
        cv2.rectangle(
            frame,
            (bar_x + 2, bar_y + 2),
            (bar_x + int((bar_w - 4) * progress), bar_y + 22),
            (0, 255, 0),
            -1,
        )
