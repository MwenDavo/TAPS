"""OpenCV HUD compositor for the dual-camera ADAS dashboard."""

from __future__ import annotations

import time
import cv2
import numpy as np

from taps.config.settings import DashboardConfig
from taps.fusion.evaluator import ThreatFusionEvaluator
from taps.models.telemetry import (
    DriverTelemetry,
    RoadTelemetry,
    ThreatAssessment,
    ThreatLevel,
    ViewMode,
)
from taps.ui.audio import AudioAlertService


class DashboardRenderer:
    """
    Composes the road and driver camera streams with real-time telemetry
    into a single window buffer.
    """

    def __init__(self, config: DashboardConfig | None = None) -> None:
        self._config = config or DashboardConfig()
        self._fusion_evaluator = ThreatFusionEvaluator()
        self._audio_service = AudioAlertService(
            cooldown_s=self._config.audio_cooldown_s
        )

        self._fit_buffers: dict[tuple[int, int], np.ndarray] = {}
        self._placeholder_cache: dict[tuple[int, int, str], np.ndarray] = {}
        self._main_canvas_buf: np.ndarray | None = None

    def _fit_frame(
        self,
        frame: np.ndarray | None,
        target_w: int,
        target_h: int,
    ) -> np.ndarray:
        """Resizes a frame to fit within (target_w, target_h) preserving aspect ratio."""
        key = (target_w, target_h)
        if key not in self._fit_buffers:
            self._fit_buffers[key] = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        buf = self._fit_buffers[key]
        buf[:] = (18, 16, 16)

        if frame is None or frame.size == 0:
            return buf

        h, w = frame.shape[:2]
        if w == target_w and h == target_h:
            buf[:] = frame
            return buf

        scale = min(target_w / w, target_h / h)
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))

        pad_x = (target_w - nw) // 2
        pad_y = (target_h - nh) // 2
        cv2.resize(
            frame,
            (nw, nh),
            dst=buf[pad_y : pad_y + nh, pad_x : pad_x + nw],
            interpolation=cv2.INTER_LINEAR,
        )
        return buf

    def _make_placeholder_frame(
        self,
        width: int,
        height: int,
        title: str,
        subtitle: str,
    ) -> np.ndarray:
        """Builds and caches a placeholder panel while a camera stream initializes."""
        key = (width, height, title)
        if key in self._placeholder_cache:
            return self._placeholder_cache[key]

        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:] = (26, 22, 20)

        step = 40
        for x in range(0, width, step):
            cv2.line(panel, (x, 0), (x, height), (34, 28, 26), 1)
        for y in range(0, height, step):
            cv2.line(panel, (0, y), (width, y), (34, 28, 26), 1)

        cv2.rectangle(panel, (10, 10), (width - 10, height - 10), (60, 50, 45), 2)

        center_y = height // 2
        cv2.putText(
            panel,
            title,
            (max(20, width // 2 - 200), center_y - 15),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            (0, 215, 255),
            2,
        )
        cv2.putText(
            panel,
            subtitle,
            (max(20, width // 2 - 180), center_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (170, 170, 170),
            1,
        )
        self._placeholder_cache[key] = panel
        return panel

    def _prepare_panel(
        self,
        frame: np.ndarray | None,
        target_w: int,
        target_h: int,
        placeholder_title: str,
        placeholder_subtitle: str,
    ) -> np.ndarray:
        if frame is None:
            return self._make_placeholder_frame(
                target_w, target_h, placeholder_title, placeholder_subtitle
            )
        return self._fit_frame(frame, target_w, target_h)

    def _draw_header(
        self,
        canvas: np.ndarray,
        assessment: ThreatAssessment,
        view_mode: ViewMode,
        audio_enabled: bool,
        ui_fps: float,
        canvas_w: int,
    ) -> None:
        header_h = self._config.header_height
        cv2.rectangle(canvas, (0, 0), (canvas_w, header_h), (32, 28, 26), -1)
        cv2.line(canvas, (0, header_h), (canvas_w, header_h), (55, 48, 45), 2)

        cv2.putText(
            canvas,
            "TAPS ADAS",
            (25, 34),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (0, 230, 255),
            2,
        )
        cv2.putText(
            canvas,
            "Traffic Accident Prevention System | Dual-Camera Safety Fusion",
            (25, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
        )

        badge_color = assessment.badge_color
        is_flash_on = int(time.time() * 3.5) % 2 == 0
        if assessment.level == ThreatLevel.CRITICAL and not is_flash_on:
            badge_color = (0, 0, 140)

        badge_w = 640
        badge_h = 44
        bx1 = (canvas_w - badge_w) // 2
        by1 = (header_h - badge_h) // 2
        cv2.rectangle(
            canvas, (bx1, by1), (bx1 + badge_w, by1 + badge_h), badge_color, -1
        )
        cv2.rectangle(
            canvas, (bx1, by1), (bx1 + badge_w, by1 + badge_h), (255, 255, 255), 1
        )

        text_size, _ = cv2.getTextSize(
            assessment.badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        tx = bx1 + (badge_w - text_size[0]) // 2
        ty = by1 + (badge_h + text_size[1]) // 2
        cv2.putText(
            canvas,
            assessment.badge_text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        sound_str = "ON" if audio_enabled else "MUTE"
        cv2.putText(
            canvas,
            f"Layout [V]: {view_mode.label} | Audio [M]: {sound_str}",
            (canvas_w - 410, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 210, 210),
            1,
        )
        cv2.putText(
            canvas,
            f"[Q] Quit | [N] Video | [C] Calib | [P] Mesh | FPS: {ui_fps:.0f}",
            (canvas_w - 410, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (160, 160, 160),
            1,
        )

    def _draw_camera_panels(
        self,
        canvas: np.ndarray,
        road_frame: np.ndarray | None,
        driver_frame: np.ndarray | None,
        driver_tel: DriverTelemetry,
        road_tel: RoadTelemetry,
        view_mode: ViewMode,
        canvas_w: int,
        panel_y1: int,
        panel_y2: int,
    ) -> None:
        panel_h = panel_y2 - panel_y1
        ego_is_moving = road_tel.ego_is_moving

        road_hazard_active = ego_is_moving and (
            road_tel.collision_warning or (road_tel.cut_in_warning is not None)
        )
        road_border_color = (0, 0, 230) if road_hazard_active else (0, 180, 80)

        driver_alert_active = ego_is_moving and driver_tel.is_inattentive
        driver_border_color = (0, 0, 230) if driver_alert_active else (0, 180, 80)

        road_title = "ROAD MONITOR INITIALIZING"
        road_sub = "Loading YOLO11 neural tracker & stream..."
        driver_title = "DRIVER MONITOR INITIALIZING"
        driver_sub = "Connecting In-Cabin Camera & MediaPipe..."

        if view_mode == ViewMode.SPLIT_62_38:
            left_w = int((canvas_w - 30) * 0.62)
            right_w = canvas_w - 30 - left_w

            rx1, rx2 = 12, 12 + left_w
            dx1, dx2 = 18 + left_w, canvas_w - 12

            road_fitted = self._prepare_panel(
                road_frame, left_w, panel_h, road_title, road_sub
            )
            canvas[panel_y1:panel_y2, rx1:rx2] = road_fitted
            cv2.rectangle(
                canvas, (rx1, panel_y1), (rx2, panel_y2), road_border_color, 2
            )
            cv2.rectangle(
                canvas,
                (rx1, panel_y1),
                (rx1 + 320, panel_y1 + 26),
                (35, 28, 26),
                -1,
            )
            cv2.rectangle(
                canvas,
                (rx1, panel_y1),
                (rx1 + 320, panel_y1 + 26),
                road_border_color,
                1,
            )
            cv2.putText(
                canvas,
                "ROAD CAM | YOLO11 + BYTETRACK",
                (rx1 + 10, panel_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
            )

            driver_fitted = self._prepare_panel(
                driver_frame, right_w, panel_h, driver_title, driver_sub
            )
            canvas[panel_y1:panel_y2, dx1:dx2] = driver_fitted
            cv2.rectangle(
                canvas, (dx1, panel_y1), (dx2, panel_y2), driver_border_color, 2
            )
            cv2.rectangle(
                canvas,
                (dx1, panel_y1),
                (dx1 + 310, panel_y1 + 26),
                (35, 28, 26),
                -1,
            )
            cv2.rectangle(
                canvas,
                (dx1, panel_y1),
                (dx1 + 310, panel_y1 + 26),
                driver_border_color,
                1,
            )
            cv2.putText(
                canvas,
                "DRIVER CAM | MEDIAPIPE FACE MESH",
                (dx1 + 10, panel_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
            )

        elif view_mode == ViewMode.SPLIT_50_50:
            half_w = (canvas_w - 30) // 2
            rx1, rx2 = 12, 12 + half_w
            dx1, dx2 = 18 + half_w, canvas_w - 12

            road_fitted = self._prepare_panel(
                road_frame, half_w, panel_h, road_title, road_sub
            )
            canvas[panel_y1:panel_y2, rx1:rx2] = road_fitted
            cv2.rectangle(
                canvas, (rx1, panel_y1), (rx2, panel_y2), road_border_color, 2
            )
            cv2.rectangle(
                canvas,
                (rx1, panel_y1),
                (rx1 + 290, panel_y1 + 26),
                (35, 28, 26),
                -1,
            )
            cv2.rectangle(
                canvas,
                (rx1, panel_y1),
                (rx1 + 290, panel_y1 + 26),
                road_border_color,
                1,
            )
            cv2.putText(
                canvas,
                "ROAD CAM | FORWARD ADAS",
                (rx1 + 10, panel_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
            )

            driver_fitted = self._prepare_panel(
                driver_frame, half_w, panel_h, driver_title, driver_sub
            )
            canvas[panel_y1:panel_y2, dx1:dx2] = driver_fitted
            cv2.rectangle(
                canvas, (dx1, panel_y1), (dx2, panel_y2), driver_border_color, 2
            )
            cv2.rectangle(
                canvas,
                (dx1, panel_y1),
                (dx1 + 290, panel_y1 + 26),
                (35, 28, 26),
                -1,
            )
            cv2.rectangle(
                canvas,
                (dx1, panel_y1),
                (dx1 + 290, panel_y1 + 26),
                driver_border_color,
                1,
            )
            cv2.putText(
                canvas,
                "DRIVER CAM | IN-CABIN DMS",
                (dx1 + 10, panel_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
            )

        else:
            full_w = canvas_w - 24
            road_fitted = self._prepare_panel(
                road_frame, full_w, panel_h, road_title, road_sub
            )
            canvas[panel_y1:panel_y2, 12 : 12 + full_w] = road_fitted
            cv2.rectangle(
                canvas, (12, panel_y1), (12 + full_w, panel_y2), road_border_color, 2
            )

            inset_w = 400
            inset_h = int(inset_w * 0.75)
            ix2 = canvas_w - 24
            ix1 = ix2 - inset_w
            iy1 = panel_y1 + 12
            iy2 = iy1 + inset_h

            driver_fitted = self._prepare_panel(
                driver_frame, inset_w, inset_h, driver_title, driver_sub
            )
            canvas[iy1:iy2, ix1:ix2] = driver_fitted
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), driver_border_color, 3)

            cv2.rectangle(
                canvas, (ix1, iy1), (ix1 + 180, iy1 + 24), (35, 28, 26), -1
            )
            cv2.rectangle(
                canvas, (ix1, iy1), (ix1 + 180, iy1 + 24), driver_border_color, 1
            )
            cv2.putText(
                canvas,
                "DRIVER CAM (PiP)",
                (ix1 + 8, iy1 + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
            )

    @staticmethod
    def _draw_alert_banner(
        canvas: np.ndarray,
        assessment: ThreatAssessment,
        canvas_w: int,
        panel_y2: int,
    ) -> None:
        if not assessment.banner_text or assessment.level < ThreatLevel.WARNING:
            return

        banner_h = 48
        by = panel_y2 - banner_h - 12
        bw = canvas_w - 60
        bx = 30

        banner_bg = (
            (0, 0, 220)
            if assessment.level == ThreatLevel.CRITICAL
            else (0, 100, 240)
        )
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + banner_h), banner_bg, -1)
        cv2.rectangle(
            canvas, (bx, by), (bx + bw, by + banner_h), (255, 255, 255), 2
        )

        banner_size, _ = cv2.getTextSize(
            assessment.banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2
        )
        btx = bx + (bw - banner_size[0]) // 2
        bty = by + (banner_h + banner_size[1]) // 2
        cv2.putText(
            canvas,
            assessment.banner_text,
            (btx, bty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
        )

    def _draw_footer(
        self,
        canvas: np.ndarray,
        driver_tel: DriverTelemetry,
        road_tel: RoadTelemetry,
        canvas_w: int,
        canvas_h: int,
    ) -> None:
        footer_h = self._config.footer_height
        fy1 = canvas_h - footer_h
        cv2.rectangle(canvas, (0, fy1), (canvas_w, canvas_h), (28, 24, 22), -1)
        cv2.line(canvas, (0, fy1), (canvas_w, fy1), (55, 48, 45), 2)
        cv2.line(
            canvas,
            (canvas_w // 2, fy1 + 6),
            (canvas_w // 2, canvas_h - 6),
            (55, 48, 45),
            1,
        )

        motion_tag = " [Ego: MOVING]" if road_tel.ego_is_moving else " [Ego: STOPPED]"
        dist_str = (
            f"{road_tel.closest_distance:.1f}m"
            if road_tel.closest_distance is not None
            else "--"
        )
        ttc_str = (
            f"{road_tel.closest_ttc:.1f}s"
            if road_tel.closest_ttc is not None
            else "--"
        )
        boost_str = (
            " | SENSITIVITY: BOOSTED" if road_tel.driver_inattentive_boost else ""
        )

        cv2.putText(
            canvas,
            f"ROAD STATUS: {road_tel.status}{motion_tag}{boost_str}",
            (25, fy1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 230, 255),
            2,
        )
        cv2.putText(
            canvas,
            f"Targets Tracked: {road_tel.tracked_count} | Closest Lead: {dist_str} | Min TTC: {ttc_str} | FPS: {road_tel.fps:.1f}",
            (25, fy1 + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (190, 190, 190),
            1,
        )

        mid_x = canvas_w // 2 + 25
        cv2.putText(
            canvas,
            f"DRIVER STATUS: {driver_tel.status} | Gaze: {driver_tel.gaze} | Yawns: {driver_tel.yawn_count}",
            (mid_x, fy1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 230, 255),
            2,
        )
        cv2.putText(
            canvas,
            f"EAR: {driver_tel.ear:.2f} | Pitch: {driver_tel.rel_pitch:+.0f} deg | Yaw: {driver_tel.rel_yaw:+.0f} deg | FPS: {driver_tel.fps:.1f}",
            (mid_x, fy1 + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (190, 190, 190),
            1,
        )

    def render(
        self,
        road_frame: np.ndarray | None,
        driver_frame: np.ndarray | None,
        driver_tel: DriverTelemetry,
        road_tel: RoadTelemetry,
        view_mode: ViewMode = ViewMode.SPLIT_62_38,
        audio_enabled: bool = True,
        ui_fps: float = 0.0,
        canvas_w: int | None = None,
        canvas_h: int | None = None,
    ) -> np.ndarray:
        w = canvas_w or self._config.canvas_width
        h = canvas_h or self._config.canvas_height

        if self._main_canvas_buf is None or self._main_canvas_buf.shape != (h, w, 3):
            self._main_canvas_buf = np.zeros((h, w, 3), dtype=np.uint8)
        canvas = self._main_canvas_buf
        canvas[:] = (20, 18, 18)

        assessment = self._fusion_evaluator.evaluate(driver_tel, road_tel)
        if assessment.requires_audio and audio_enabled:
            self._audio_service.trigger_critical_alert()

        self._draw_header(canvas, assessment, view_mode, audio_enabled, ui_fps, w)

        panel_y1 = self._config.header_height + 8
        panel_y2 = h - self._config.footer_height - 8

        self._draw_camera_panels(
            canvas=canvas,
            road_frame=road_frame,
            driver_frame=driver_frame,
            driver_tel=driver_tel,
            road_tel=road_tel,
            view_mode=view_mode,
            canvas_w=w,
            panel_y1=panel_y1,
            panel_y2=panel_y2,
        )

        self._draw_alert_banner(canvas, assessment, w, panel_y2)
        self._draw_footer(canvas, driver_tel, road_tel, w, h)

        return canvas
