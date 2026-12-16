"""Forward road perception worker and process entry point."""

from __future__ import annotations

from collections.abc import MutableMapping
import multiprocessing as mp
import queue
import time
from typing import Any
import cv2
import numpy as np

from taps.config.settings import RoadConfig
from taps.models.telemetry import RoadTelemetry
from taps.road.detector import ModelLoader
from taps.road.geometry import RoadGeometry
from taps.road.odometry import VisualOdometry
from taps.road.tracker import FrameTrackingResult, HazardTracker


class RoadMonitor:
    """
    Forward road perception pipeline combining YOLO11 + ByteTrack tracking,
    Lucas-Kanade visual odometry, monocular distance/TTC estimation, lateral
    cut-in trajectory projection, and traffic light state classification.
    """

    def __init__(
        self,
        output_queue: mp.Queue,
        shared_state: MutableMapping[str, Any],
        video_source: int | str = "road_camera_videos/scenario_01_sudden_brake_day.mp4",
        config: RoadConfig | None = None,
    ) -> None:
        self._output_queue = output_queue
        self._shared_state = shared_state
        self._current_source = video_source
        self._config = config or RoadConfig()
        self._geometry = RoadGeometry(self._config)
        self._odometry = VisualOdometry(self._config)
        self._tracker = HazardTracker(self._config, self._geometry)

    @staticmethod
    def _open_capture(video_source: int | str) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(video_source)
        if isinstance(video_source, str) and (
            not capture.isOpened() or not capture.grab()
        ):
            capture.release()
            capture = cv2.VideoCapture(
                video_source,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE],
            )
        return capture

    @staticmethod
    def _draw_hud_overlay(
        frame: np.ndarray,
        fps: float,
        ego_is_moving: bool,
        tracking_result: FrameTrackingResult,
    ) -> None:
        motion_str = "MOVING" if ego_is_moving else "STOPPED"
        cv2.putText(
            frame,
            f"Road FPS: {fps:.1f} | Ego: {motion_str} | Tracked: {len(tracking_result.active_ids)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        if tracking_result.collision_warning:
            cv2.putText(
                frame,
                "BRAKE! COLLISION RISK!",
                (50, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 255),
                4,
            )
        elif tracking_result.cut_in_warning:
            cv2.putText(
                frame,
                tracking_result.cut_in_warning,
                (50, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 69, 255),
                3,
            )
        elif tracking_result.stop_infra_warning:
            cv2.putText(
                frame,
                tracking_result.stop_infra_warning,
                (50, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 165, 255),
                3,
            )

    @staticmethod
    def _build_road_status(
        ego_is_moving: bool,
        tracking_result: FrameTrackingResult,
    ) -> str:
        if tracking_result.collision_warning:
            return "COLLISION RISK"
        if tracking_result.cut_in_warning:
            return "CUT-IN DETECTED"
        if tracking_result.stop_infra_warning:
            return "INFRASTRUCTURE STOP"
        if tracking_result.has_lead_in_lane:
            dist = tracking_result.closest_distance
            has_dist = dist != float("inf")
            if not ego_is_moving:
                return f"STOPPED IN TRAFFIC ({dist:.1f}m)" if has_dist else "STOPPED IN TRAFFIC"
            return f"FOLLOWING LEAD ({dist:.1f}m)" if has_dist else "FOLLOWING LEAD"
        return "LANE CLEAR"

    def run(self) -> None:
        model, target_device, model_desc = ModelLoader.load_best_model()
        print(f"\n[Road Monitor] Initialized: {model_desc}")

        is_gpu_accelerated = ModelLoader.is_hardware_accelerated(
            target_device, model_desc
        )
        infer_imgsz = (
            self._config.gpu_infer_imgsz
            if is_gpu_accelerated
            else self._config.cpu_infer_imgsz
        )
        filter_class_ids = list(self._config.target_classes.keys())

        capture = self._open_capture(self._current_source)
        raw_fps = capture.get(cv2.CAP_PROP_FPS)
        target_fps = (
            raw_fps
            if (raw_fps and 1.0 <= raw_fps <= 120.0)
            else self._config.default_fps
        )
        frame_interval = 1.0 / target_fps

        prev_frame_time = time.perf_counter()
        fps = 0.0
        frame_count = 0

        while self._shared_state.get("running", True):
            loop_start = time.perf_counter()

            requested_source = self._shared_state.get(
                "road_video_source", self._current_source
            )
            if requested_source != self._current_source:
                capture.release()
                self._current_source = requested_source
                capture = self._open_capture(self._current_source)
                raw_fps = capture.get(cv2.CAP_PROP_FPS)
                target_fps = (
                    raw_fps
                    if (raw_fps and 1.0 <= raw_fps <= 120.0)
                    else self._config.default_fps
                )
                frame_interval = 1.0 / target_fps
                self._tracker.reset()
                self._odometry.reset()
                frame_count = 1
                if getattr(model, "predictor", None) is not None and getattr(
                    model.predictor, "trackers", None
                ):
                    try:
                        model.predictor.trackers[0].reset()
                    except (AttributeError, IndexError, RuntimeError):
                        pass

            ret, frame = capture.read()
            if not ret:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._tracker.reset_for_loop()
                self._odometry.reset()
                ret, frame = capture.read()
                if not ret:
                    time.sleep(0.05)
                    continue

            if frame.shape[1] > self._config.max_process_width:
                frame = cv2.resize(
                    frame,
                    (self._config.max_process_width, self._config.max_process_height),
                    interpolation=cv2.INTER_LINEAR,
                )

            now = time.perf_counter()
            dt = max(1e-3, now - prev_frame_time)
            prev_frame_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            frame_h, frame_w = frame.shape[:2]
            ego_is_moving = self._odometry.update(frame)

            driver_tel = self._shared_state.get("driver_telemetry", {})
            driver_inattentive = ego_is_moving and (
                driver_tel.get("is_distracted", False)
                or driver_tel.get("is_drowsy", False)
                or driver_tel.get("face_missing", False)
            )

            lane_poly = self._geometry.get_ego_lane_polygon(frame_w, frame_h)
            self._geometry.draw_ego_lane_overlay(frame, lane_poly, driver_inattentive)

            frame_count += 1
            is_detection_frame = True if is_gpu_accelerated else (frame_count % 2 == 0)

            if is_detection_frame:
                results = model.track(
                    frame,
                    classes=filter_class_ids,
                    imgsz=infer_imgsz,
                    conf=self._config.conf_threshold,
                    iou=self._config.iou_threshold,
                    persist=True,
                    tracker=self._config.tracker_config,
                    stream=True,
                    verbose=False,
                    device=target_device,
                )
                tracking_result = self._tracker.process_detections(
                    results=results,
                    frame=frame,
                    lane_poly=lane_poly,
                    ego_is_moving=ego_is_moving,
                    driver_inattentive=driver_inattentive,
                    now=now,
                )
            else:
                tracking_result = self._tracker.predict_intermediate_frame(
                    model=model,
                    dt=dt,
                    frame_w=frame_w,
                    frame_h=frame_h,
                )

            self._tracker.draw_visual_objects(frame, tracking_result.visual_objects)
            self._tracker.prune_stale_tracks(tracking_result.active_ids, now)
            self._draw_hud_overlay(frame, fps, ego_is_moving, tracking_result)

            road_status_str = self._build_road_status(ego_is_moving, tracking_result)
            closest_dist = tracking_result.closest_distance
            closest_ttc = tracking_result.closest_ttc

            telemetry = RoadTelemetry(
                status=road_status_str,
                collision_warning=tracking_result.collision_warning,
                cut_in_warning=tracking_result.cut_in_warning,
                stop_infra_warning=tracking_result.stop_infra_warning,
                tracked_count=len(tracking_result.active_ids),
                closest_distance=float(closest_dist) if closest_dist != float("inf") else None,
                closest_ttc=float(closest_ttc) if closest_ttc != float("inf") else None,
                ego_is_moving=ego_is_moving,
                driver_inattentive_boost=driver_inattentive,
                fps=float(fps),
            )
            self._shared_state["road_telemetry"] = telemetry.to_dict()

            try:
                self._output_queue.put(frame, block=False)
            except queue.Full:
                pass

            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        capture.release()


def run_road_monitor(
    output_queue: mp.Queue,
    shared_state: MutableMapping[str, Any],
    video_source: int | str = "road_camera_videos/scenario_01_sudden_brake_day.mp4",
) -> None:
    """Process target for the forward road monitor."""
    monitor = RoadMonitor(
        output_queue=output_queue,
        shared_state=shared_state,
        video_source=video_source,
    )
    monitor.run()
