"""Application orchestrator and multiprocessing lifecycle manager for TAPS."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import sys
import time
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from taps.config.settings import DashboardConfig
from taps.driver.monitor import run_driver_monitor
from taps.models.telemetry import (
    DriverTelemetry,
    LandmarkDrawMode,
    RoadTelemetry,
    ViewMode,
)
from taps.road.monitor import run_road_monitor
from taps.ui.dashboard import DashboardRenderer


class TAPSApplication:
    """
    Coordinates the driver and road worker processes, IPC frame queues,
    shared telemetry state, and main OpenCV window event loop.
    """

    def __init__(
        self,
        driver_source: int | str = 0,
        road_video_source: int | str = "road_camera_videos/scenario_01_sudden_brake_day.mp4",
        dashboard_config: DashboardConfig | None = None,
    ) -> None:
        self._driver_source = driver_source
        self._road_video_source = road_video_source
        self._config = dashboard_config or DashboardConfig()
        self._renderer = DashboardRenderer(self._config)
        self._available_videos = self._discover_road_videos(road_video_source)

        self._view_mode = ViewMode.SPLIT_62_38
        self._audio_enabled = True

    @staticmethod
    def _discover_road_videos(initial_source: int | str) -> list[str]:
        video_dir = Path("road_camera_videos")
        videos = (
            sorted(p.as_posix() for p in video_dir.glob("*.mp4"))
            if video_dir.is_dir()
            else []
        )
        if isinstance(initial_source, str):
            initial_path = Path(initial_source)
            norm_path = initial_path.as_posix()
            if norm_path not in videos and initial_path.exists():
                videos.append(norm_path)
        return videos

    @staticmethod
    def _print_banner() -> None:
        print("=" * 72)
        print("  TAPS: Traffic Accident Prevention System (Dual-Camera ADAS Fusion)")
        print("=" * 72)
        print("  Controls:")
        print("    [Q] Quit Application")
        print("    [V] Toggle Layout (Split 62/38 -> Split 50/50 -> PiP Inset)")
        print("    [N] Cycle Forward Road Test Video")
        print("    [C] Recalibrate Driver Neutral Baseline")
        print("    [P] Cycle Facial Mesh Rendering Mode")
        print("    [M] Toggle Audio Alerts (Mute / Unmute)")
        print("=" * 72)

    @staticmethod
    def _drain_queue(q: mp.Queue) -> np.ndarray | None:
        latest_frame: np.ndarray | None = None
        try:
            while True:
                latest_frame = q.get_nowait()
        except queue.Empty:
            pass
        return latest_frame

    def _handle_key_event(
        self, key: int, shared_state: MutableMapping[str, Any]
    ) -> bool:
        if key == ord("q"):
            print("Shutting down TAPS ADAS...")
            shared_state["running"] = False
            return False

        if key == ord("v"):
            next_mode = (int(self._view_mode) + 1) % len(ViewMode)
            self._view_mode = ViewMode(next_mode)
            print(f"Switched layout to: {self._view_mode.full_name}")

        elif key == ord("n"):
            if len(self._available_videos) > 1:
                curr = Path(str(shared_state.get("road_video_source", ""))).as_posix()
                idx = (
                    (self._available_videos.index(curr) + 1)
                    % len(self._available_videos)
                    if curr in self._available_videos
                    else 0
                )
                next_vid = self._available_videos[idx]
                shared_state["road_video_source"] = next_vid
                print(f"Switched road video stream to: {next_vid}")

        elif key == ord("p"):
            next_draw = (int(shared_state.get("draw_mode", 0)) + 1) % len(
                LandmarkDrawMode
            )
            shared_state["draw_mode"] = next_draw
            print(f"Landmark draw mode: {LandmarkDrawMode(next_draw).name}")

        elif key == ord("c"):
            print("Recalibrating driver baseline (look forward)...")
            shared_state["recalibrate"] = True

        elif key == ord("m"):
            self._audio_enabled = not self._audio_enabled
            state_str = "ENABLED" if self._audio_enabled else "MUTED"
            print(f"Audio alerts: {state_str}")

        return True

    def run(self) -> None:
        driver_queue: mp.Queue = mp.Queue(maxsize=1)
        road_queue: mp.Queue = mp.Queue(maxsize=1)

        manager = mp.Manager()
        shared_state = manager.dict()
        shared_state["running"] = True
        shared_state["draw_mode"] = int(LandmarkDrawMode.FULL_MESH)
        shared_state["recalibrate"] = False
        shared_state["road_video_source"] = self._road_video_source
        shared_state["driver_telemetry"] = {}
        shared_state["road_telemetry"] = {}

        driver_proc = mp.Process(
            target=run_driver_monitor,
            args=(driver_queue, shared_state, self._driver_source),
            daemon=True,
        )
        road_proc = mp.Process(
            target=run_road_monitor,
            args=(road_queue, shared_state, self._road_video_source),
            daemon=True,
        )

        if sys.platform == "darwin":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        driver_proc.start()
        road_proc.start()

        window_name = self._config.window_name
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            window_name,
            self._config.canvas_width,
            self._config.canvas_height,
        )

        self._print_banner()

        last_driver_frame: np.ndarray | None = None
        last_road_frame: np.ndarray | None = None
        prev_loop_time = time.perf_counter()
        ui_fps = 0.0
        target_ui_interval = 1.0 / self._config.target_ui_fps

        try:
            while True:
                loop_start = time.perf_counter()
                dt = max(1e-3, loop_start - prev_loop_time)
                prev_loop_time = loop_start
                ui_fps = (
                    0.9 * ui_fps + 0.1 * (1.0 / dt) if ui_fps > 0 else (1.0 / dt)
                )

                new_driver_frame = self._drain_queue(driver_queue)
                if new_driver_frame is not None:
                    last_driver_frame = new_driver_frame

                new_road_frame = self._drain_queue(road_queue)
                if new_road_frame is not None:
                    last_road_frame = new_road_frame

                driver_tel = DriverTelemetry.from_dict(
                    shared_state.get("driver_telemetry", {})
                )
                road_tel = RoadTelemetry.from_dict(
                    shared_state.get("road_telemetry", {})
                )

                dashboard_canvas = self._renderer.render(
                    road_frame=last_road_frame,
                    driver_frame=last_driver_frame,
                    driver_tel=driver_tel,
                    road_tel=road_tel,
                    view_mode=self._view_mode,
                    audio_enabled=self._audio_enabled,
                    ui_fps=ui_fps,
                )

                cv2.imshow(window_name, dashboard_canvas)

                key = cv2.waitKey(1) & 0xFF
                if key != 0xFF and not self._handle_key_event(key, shared_state):
                    break

                elapsed = time.perf_counter() - loop_start
                sleep_time = target_ui_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            shared_state["running"] = False
            self._drain_queue(driver_queue)
            self._drain_queue(road_queue)
            driver_proc.join(timeout=2)
            road_proc.join(timeout=2)
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TAPS: Traffic Accident Prevention System (Dual-Camera ADAS)"
    )
    parser.add_argument(
        "--road-video",
        type=str,
        default="road_camera_videos/scenario_01_sudden_brake_day.mp4",
        help="Path or camera index for the forward road perception stream",
    )
    parser.add_argument(
        "--driver-cam",
        type=str,
        default="0",
        help="Webcam device index (e.g. 0) or video file path for the in-cabin driver monitor",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    driver_source: int | str = (
        int(args.driver_cam) if args.driver_cam.isdigit() else args.driver_cam
    )
    road_video_source: int | str = (
        int(args.road_video) if args.road_video.isdigit() else args.road_video
    )

    app = TAPSApplication(
        driver_source=driver_source,
        road_video_source=road_video_source,
    )
    app.run()
