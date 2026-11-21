"""In-cabin driver monitoring worker and process entry point."""

from __future__ import annotations

from collections.abc import MutableMapping, Sequence
import multiprocessing
import queue
import time
from typing import Any
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from taps.config.settings import DMSConfig
from taps.driver.calibration import DriverCalibrator
from taps.driver.geometry import FacialGeometryAnalyzer
from taps.models.telemetry import DriverTelemetry, LandmarkDrawMode


class DriverMonitor:
    """
    Processes in-cabin video frames using MediaPipe Face Landmarker to track
    eye closure (EAR), yawning (MAR), 3D head pose, and 2D iris gaze.
    """

    def __init__(
        self,
        output_queue: multiprocessing.Queue,
        shared_state: MutableMapping[str, Any],
        camera_id: int | str = 0,
        config: DMSConfig | None = None,
    ) -> None:
        self._output_queue = output_queue
        self._shared_state = shared_state
        self._camera_id = camera_id
        self._config = config or DMSConfig()
        self._calibrator = DriverCalibrator(self._config)
        self._geometry = FacialGeometryAnalyzer()

        self._smoothed_ear: float | None = None
        self._smoothed_mar: float | None = None
        self._smoothed_pitch: float | None = None
        self._smoothed_yaw: float | None = None
        self._smoothed_roll: float | None = None
        self._smoothed_gaze_h: float | None = None

        self._eyes_closed_since: float | None = None
        self._yawning_since: float | None = None
        self._yawn_count: int = 0
        self._yawn_registered_for_current: bool = False
        self._distracted_since: float | None = None
        self._face_missing_since: float | None = None

    def _reset_timers(self) -> None:
        self._eyes_closed_since = None
        self._yawning_since = None
        self._distracted_since = None
        self._face_missing_since = None

    def _build_landmarker_options(self) -> vision.FaceLandmarkerOptions:
        base_options = python.BaseOptions(
            model_asset_path=self._config.model_asset_path
        )
        return vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self._config.num_faces,
            min_face_detection_confidence=self._config.min_detection_confidence,
            min_face_presence_confidence=self._config.min_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
            output_facial_transformation_matrixes=True,
        )

    def _update_smoothed_metrics(
        self,
        face_landmarks: Sequence[Any],
        transformation_matrixes: Sequence[np.ndarray] | None,
        frame_w: int,
        frame_h: int,
        now: float,
    ) -> tuple[float, float, float, float, float, float, bool]:
        alpha = self._config.ema_alpha

        right_ear = self._geometry.compute_ear(
            self._config.right_eye_indices, face_landmarks, frame_w, frame_h
        )
        left_ear = self._geometry.compute_ear(
            self._config.left_eye_indices, face_landmarks, frame_w, frame_h
        )
        raw_ear = (right_ear + left_ear) / 2.0
        ear = (
            raw_ear
            if self._smoothed_ear is None
            else (alpha * raw_ear + (1.0 - alpha) * self._smoothed_ear)
        )
        self._smoothed_ear = ear

        raw_mar = self._geometry.compute_mar(face_landmarks, frame_w, frame_h)
        mar = (
            raw_mar
            if self._smoothed_mar is None
            else (alpha * raw_mar + (1.0 - alpha) * self._smoothed_mar)
        )
        self._smoothed_mar = mar

        if transformation_matrixes:
            t_mat = transformation_matrixes[0]
            raw_pitch, raw_yaw, raw_roll = self._geometry.compute_head_pose_from_matrix(t_mat)
        else:
            raw_pitch, raw_yaw, raw_roll = self._geometry.compute_head_pose_fallback(
                face_landmarks, frame_w, frame_h
            )

        pitch = (
            raw_pitch
            if self._smoothed_pitch is None
            else (alpha * raw_pitch + (1.0 - alpha) * self._smoothed_pitch)
        )
        yaw = (
            raw_yaw
            if self._smoothed_yaw is None
            else (alpha * raw_yaw + (1.0 - alpha) * self._smoothed_yaw)
        )
        roll = (
            raw_roll
            if self._smoothed_roll is None
            else (alpha * raw_roll + (1.0 - alpha) * self._smoothed_roll)
        )
        self._smoothed_pitch = pitch
        self._smoothed_yaw = yaw
        self._smoothed_roll = roll

        has_irises = len(face_landmarks) >= 478
        if has_irises:
            left_h = self._geometry.compute_gaze_ratio(
                self._config.left_gaze_indices, face_landmarks, frame_w, frame_h
            )
            right_h = self._geometry.compute_gaze_ratio(
                self._config.right_gaze_indices, face_landmarks, frame_w, frame_h
            )
            raw_gaze_h = (left_h + right_h) / 2.0
            gaze_h = (
                raw_gaze_h
                if self._smoothed_gaze_h is None
                else (alpha * raw_gaze_h + (1.0 - alpha) * self._smoothed_gaze_h)
            )
        else:
            gaze_h = 0.50
        self._smoothed_gaze_h = gaze_h

        if not self._calibrator.is_calibrated:
            self._last_calib_progress = self._calibrator.update(
                now=now,
                raw_ear=raw_ear,
                raw_mar=raw_mar,
                raw_pitch=raw_pitch,
                raw_yaw=raw_yaw,
                raw_roll=raw_roll,
                smoothed_gaze_h=gaze_h,
            )

        return ear, mar, pitch, yaw, roll, gaze_h, has_irises

    def _draw_landmarks(
        self,
        frame: np.ndarray,
        face_landmarks: Sequence[Any],
        frame_w: int,
        frame_h: int,
    ) -> None:
        draw_mode = self._shared_state.get("draw_mode", int(LandmarkDrawMode.FULL_MESH))
        if draw_mode == LandmarkDrawMode.FULL_MESH:
            for landmark in face_landmarks[:468]:
                x = int(landmark.x * frame_w)
                y = int(landmark.y * frame_h)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
        elif draw_mode == LandmarkDrawMode.KEY_CONTOURS:
            key_indices = (
                self._config.right_eye_indices
                + self._config.left_eye_indices
                + self._config.inner_lip_indices
            )
            for index in key_indices:
                x = int(face_landmarks[index].x * frame_w)
                y = int(face_landmarks[index].y * frame_h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

    def run(self) -> None:
        options = self._build_landmarker_options()
        start_time = time.perf_counter()
        prev_frame_time = start_time
        fps = 0.0
        self._last_calib_progress = 0.0

        with vision.FaceLandmarker.create_from_options(options=options) as landmarker:
            capture = cv2.VideoCapture(self._camera_id)

            raw_fps = capture.get(cv2.CAP_PROP_FPS)
            target_fps = (
                raw_fps
                if (raw_fps and 1.0 <= raw_fps <= 120.0)
                else self._config.default_fps
            )
            frame_interval = 1.0 / target_fps

            while self._shared_state.get("running", True):
                loop_start = time.perf_counter()
                frame_available, frame = capture.read()
                if not frame_available:
                    if isinstance(self._camera_id, str):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.01)
                        continue
                    time.sleep(0.02)
                    continue

                now = time.perf_counter()
                dt = max(1e-3, now - prev_frame_time)
                prev_frame_time = now
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                if self._shared_state.get("recalibrate", False):
                    self._shared_state["recalibrate"] = False
                    self._calibrator.reset()
                    self._reset_timers()

                frame = cv2.flip(frame, 1)
                frame_h, frame_w = frame.shape[:2]

                if frame_w > self._config.mediapipe_infer_width:
                    mp_scale = float(self._config.mediapipe_infer_width) / frame_w
                    mp_w = self._config.mediapipe_infer_width
                    mp_h = max(1, int(frame_h * mp_scale))
                    mp_input = cv2.resize(frame, (mp_w, mp_h), interpolation=cv2.INTER_LINEAR)
                else:
                    mp_input = frame

                frame_rgb = cv2.cvtColor(mp_input, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                timestamp_ms = int((now - start_time) * 1000)
                detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

                gaze_text = "CENTER"
                closed_duration = 0.0
                yawn_duration = 0.0
                distracted_duration = 0.0
                missing_duration = 0.0

                if detection_result.face_landmarks:
                    self._face_missing_since = None
                    face_landmarks = detection_result.face_landmarks[0]

                    was_calibrated = self._calibrator.is_calibrated
                    ear, mar, pitch, yaw, roll, gaze_h, has_irises = (
                        self._update_smoothed_metrics(
                            face_landmarks,
                            detection_result.facial_transformation_matrixes,
                            frame_w,
                            frame_h,
                            now,
                        )
                    )

                    if not was_calibrated:
                        self._calibrator.draw_overlay(frame, self._last_calib_progress)
                    else:
                        baseline = self._calibrator.baseline
                        rel_pitch = pitch - baseline.pitch
                        rel_yaw = yaw - baseline.yaw
                        rel_roll = roll - baseline.roll
                        rel_gaze_h = gaze_h - baseline.gaze_h

                        if ear < baseline.ear_threshold:
                            if self._eyes_closed_since is None:
                                self._eyes_closed_since = now
                            closed_duration = now - self._eyes_closed_since
                        else:
                            self._eyes_closed_since = None
                            closed_duration = 0.0

                        if mar > self._config.mar_yawn_threshold:
                            if self._yawning_since is None:
                                self._yawning_since = now
                            yawn_duration = now - self._yawning_since
                            if (
                                yawn_duration >= self._config.yawn_time_threshold_s
                                and not self._yawn_registered_for_current
                            ):
                                self._yawn_count += 1
                                self._yawn_registered_for_current = True
                        else:
                            self._yawning_since = None
                            yawn_duration = 0.0
                            self._yawn_registered_for_current = False

                        cv2.putText(
                            frame,
                            f"EAR: {ear:.2f} (Thr:{baseline.ear_threshold:.2f}) | MAR: {mar:.2f} | FPS: {fps:.1f}",
                            (30, 38),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 0),
                            2,
                        )

                        cv2.putText(
                            frame,
                            f"Rel Pitch: {rel_pitch:+.0f}  Yaw: {rel_yaw:+.0f}  Roll: {rel_roll:+.0f} deg | Yawns: {self._yawn_count}",
                            (30, 68),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 0),
                            2,
                        )

                        is_distracted_gaze = False
                        if has_irises:
                            if rel_gaze_h < -self._config.gaze_deviation_threshold:
                                gaze_text = "RIGHT"
                                is_distracted_gaze = True
                            elif rel_gaze_h > self._config.gaze_deviation_threshold:
                                gaze_text = "LEFT"
                                is_distracted_gaze = True
                            else:
                                gaze_text = "CENTER"

                            cv2.putText(
                                frame,
                                f"Gaze: {gaze_text} ({rel_gaze_h:+.2f})",
                                (30, 98),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 255),
                                2,
                            )

                            for iris_idx in self._config.iris_center_indices:
                                ix = int(face_landmarks[iris_idx].x * frame_w)
                                iy = int(face_landmarks[iris_idx].y * frame_h)
                                cv2.circle(frame, (ix, iy), 3, (0, 0, 255), -1)

                        instant_distracted = (
                            abs(rel_yaw) > self._config.yaw_deviation_threshold_deg
                            or rel_pitch < self._config.pitch_down_deviation_deg
                            or is_distracted_gaze
                        )
                        if instant_distracted:
                            if self._distracted_since is None:
                                self._distracted_since = now
                            distracted_duration = now - self._distracted_since
                        else:
                            self._distracted_since = None
                            distracted_duration = 0.0

                        road_tel = self._shared_state.get("road_telemetry", {})
                        ego_is_moving = road_tel.get("ego_is_moving", True)
                        if ego_is_moving:
                            if closed_duration >= self._config.drowsy_time_threshold_s:
                                cv2.putText(
                                    frame,
                                    f"DROWSY WARNING! ({closed_duration:.1f}s)",
                                    (30, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0,
                                    (0, 0, 255),
                                    3,
                                )
                            elif yawn_duration >= self._config.yawn_time_threshold_s:
                                cv2.putText(
                                    frame,
                                    f"FATIGUE: YAWNING DETECTED! ({yawn_duration:.1f}s)",
                                    (30, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9,
                                    (0, 140, 255),
                                    3,
                                )

                            if distracted_duration >= self._config.distracted_time_threshold_s:
                                cv2.putText(
                                    frame,
                                    f"DISTRACTED: EYES OFF ROAD! ({distracted_duration:.1f}s)",
                                    (30, 180),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0,
                                    (0, 165, 255),
                                    3,
                                )

                    self._draw_landmarks(frame, face_landmarks, frame_w, frame_h)

                else:
                    self._eyes_closed_since = None
                    self._yawning_since = None
                    self._distracted_since = None

                    if self._face_missing_since is None:
                        self._face_missing_since = now
                    missing_duration = now - self._face_missing_since

                    cv2.putText(
                        frame,
                        f"No Face Detected | FPS: {fps:.1f}",
                        (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 165, 255),
                        2,
                    )

                    if missing_duration >= self._config.face_missing_threshold_s:
                        cv2.putText(
                            frame,
                            f"DRIVER NOT DETECTED! ({missing_duration:.1f}s)",
                            (30, 100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            3,
                        )

                is_calibrated = self._calibrator.is_calibrated
                baseline = self._calibrator.baseline
                is_drowsy = is_calibrated and (
                    closed_duration >= self._config.drowsy_time_threshold_s
                )
                is_distracted = is_calibrated and (
                    distracted_duration >= self._config.distracted_time_threshold_s
                )
                is_yawning = is_calibrated and (
                    yawn_duration >= self._config.yawn_time_threshold_s
                )
                is_missing = (self._face_missing_since is not None) and (
                    missing_duration >= self._config.face_missing_threshold_s
                )

                if is_drowsy:
                    status_text = "DROWSY"
                elif is_distracted:
                    status_text = "DISTRACTED"
                elif is_yawning:
                    status_text = "YAWNING"
                elif is_missing:
                    status_text = "NO DRIVER"
                elif not is_calibrated:
                    status_text = "CALIBRATING"
                else:
                    status_text = "ATTENTIVE"

                telemetry = DriverTelemetry(
                    calibrated=is_calibrated,
                    status=status_text,
                    is_drowsy=is_drowsy,
                    is_distracted=is_distracted,
                    is_yawning=is_yawning,
                    face_missing=is_missing,
                    closed_duration=closed_duration,
                    distracted_duration=distracted_duration,
                    missing_duration=missing_duration,
                    yawn_count=self._yawn_count,
                    ear=float(self._smoothed_ear) if self._smoothed_ear is not None else 0.0,
                    mar=float(self._smoothed_mar) if self._smoothed_mar is not None else 0.0,
                    rel_pitch=(
                        float(self._smoothed_pitch - baseline.pitch)
                        if is_calibrated and self._smoothed_pitch is not None
                        else 0.0
                    ),
                    rel_yaw=(
                        float(self._smoothed_yaw - baseline.yaw)
                        if is_calibrated and self._smoothed_yaw is not None
                        else 0.0
                    ),
                    gaze=gaze_text,
                    fps=float(fps),
                )
                self._shared_state["driver_telemetry"] = telemetry.to_dict()

                if frame_w > self._config.ipc_max_width:
                    tx_frame = cv2.resize(
                        frame,
                        (self._config.ipc_max_width, self._config.ipc_max_height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                else:
                    tx_frame = frame

                try:
                    self._output_queue.put(tx_frame, block=False)
                except queue.Full:
                    pass

                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            capture.release()


def run_driver_monitor(
    output_queue: multiprocessing.Queue,
    shared_state: MutableMapping[str, Any],
    camera_id: int | str = 0,
) -> None:
    """Process target for the in-cabin driver monitor."""
    monitor = DriverMonitor(
        output_queue=output_queue,
        shared_state=shared_state,
        camera_id=camera_id,
    )
    monitor.run()
