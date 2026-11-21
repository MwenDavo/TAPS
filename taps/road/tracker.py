"""Multi-object kinematics tracker, TTC estimator, and cut-in hazard predictor."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np

from taps.config.settings import (
    STOP_SIGN_CLASS_ID,
    TRAFFIC_LIGHT_CLASS_ID,
    RoadConfig,
)
from taps.models.telemetry import TrackState, VisualObject
from taps.road.geometry import RoadGeometry


@dataclass
class FrameTrackingResult:
    """Aggregated hazard and tracking results for a single road frame."""

    active_ids: set[int]
    visual_objects: list[VisualObject]
    collision_warning: bool
    cut_in_warning: str | None
    stop_infra_warning: str | None
    has_lead_in_lane: bool
    closest_distance: float
    closest_ttc: float


class HazardTracker:
    """
    Maintains temporal track kinematics, decoupled center/size EMA smoothing,
    Time-To-Collision (TTC) estimation, lateral cut-in trajectory prediction,
    and alert hysteresis.
    """

    def __init__(self, config: RoadConfig, geometry: RoadGeometry) -> None:
        self._config = config
        self._geometry = geometry
        self._track_history: dict[int, TrackState] = {}

        self._collision_hold_frames: int = 0
        self._cut_in_hold_frames: int = 0
        self._last_cut_in_msg: str | None = None

        self._cached_result = FrameTrackingResult(
            active_ids=set(),
            visual_objects=[],
            collision_warning=False,
            cut_in_warning=None,
            stop_infra_warning=None,
            has_lead_in_lane=False,
            closest_distance=float("inf"),
            closest_ttc=float("inf"),
        )

    def reset(self) -> None:
        self._track_history.clear()
        self._collision_hold_frames = 0
        self._cut_in_hold_frames = 0
        self._last_cut_in_msg = None
        self._cached_result = FrameTrackingResult(
            active_ids=set(),
            visual_objects=[],
            collision_warning=False,
            cut_in_warning=None,
            stop_infra_warning=None,
            has_lead_in_lane=False,
            closest_distance=float("inf"),
            closest_ttc=float("inf"),
        )

    def reset_for_loop(self) -> None:
        self._track_history.clear()
        self._collision_hold_frames = 0
        self._cut_in_hold_frames = 0
        self._last_cut_in_msg = None

    def process_detections(
        self,
        results: Iterable[Any],
        frame: np.ndarray,
        lane_poly: np.ndarray,
        ego_is_moving: bool,
        driver_inattentive: bool,
        now: float,
    ) -> FrameTrackingResult:
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_w * frame_h
        focal_length = frame_w * 0.8
        lane_center_x = (lane_poly[0][0] + lane_poly[3][0]) / 2.0

        ttc_threshold = (
            self._config.boosted_ttc_threshold_s
            if driver_inattentive
            else self._config.normal_ttc_threshold_s
        )
        collision_dist_threshold = (
            self._config.boosted_collision_dist_m
            if driver_inattentive
            else self._config.normal_collision_dist_m
        )

        active_ids: set[int] = set()
        raw_collision_detected = False
        raw_cut_in_msg: str | None = None
        stop_infra_warning: str | None = None
        has_lead_in_lane = False
        closest_distance = float("inf")
        closest_ttc = float("inf")
        new_visual_objects: list[VisualObject] = []

        cfg = self._config

        for r in results:
            if not r.boxes:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id not in cfg.target_classes:
                    continue

                track_id = int(box.id[0]) if box.id is not None else None
                raw_x1, raw_y1, raw_x2, raw_y2 = map(float, box.xyxy[0])
                raw_cx = (raw_x1 + raw_x2) * 0.5
                raw_cy = (raw_y1 + raw_y2) * 0.5
                raw_w = max(1.0, raw_x2 - raw_x1)
                raw_h = max(1.0, raw_y2 - raw_y1)

                ttc: float | None = None
                closing_speed = 0.0
                closing_frames = 0
                hazard_frames = 0
                cutin_frames = 0
                vx, vy = 0.0, 0.0

                if track_id is not None:
                    active_ids.add(track_id)
                    if track_id in self._track_history:
                        prev = self._track_history[track_id]
                        track_dt = max(1e-3, now - prev.time)

                        scx = cfg.ema_alpha_pos * raw_cx + (1.0 - cfg.ema_alpha_pos) * prev.scx
                        scy = cfg.ema_alpha_pos * raw_cy + (1.0 - cfg.ema_alpha_pos) * prev.scy
                        sw = cfg.ema_alpha_size * raw_w + (1.0 - cfg.ema_alpha_size) * prev.sw
                        sh = cfg.ema_alpha_size * raw_h + (1.0 - cfg.ema_alpha_size) * prev.sh

                        sx1, sy1 = scx - sw * 0.5, scy - sh * 0.5
                        sx2, sy2 = scx + sw * 0.5, scy + sh * 0.5

                        raw_distance_m = self._geometry.estimate_hybrid_distance(
                            cls_id, sx1, sy1, sx2, sy2, frame_w, frame_h, focal_length
                        )
                        distance_m = (
                            cfg.ema_alpha_dist * raw_distance_m
                            + (1.0 - cfg.ema_alpha_dist) * prev.dist
                        )

                        bottom_cx = scx
                        bottom_cy = sy2

                        d_diff = prev.dist - distance_m
                        inst_speed = float(np.clip(d_diff / track_dt, -25.0, 35.0))
                        closing_speed = (
                            cfg.ema_alpha_speed * inst_speed
                            + (1.0 - cfg.ema_alpha_speed) * prev.speed
                        )

                        if d_diff > 0.025:
                            closing_frames = min(20, prev.closing_frames + 1)
                        elif d_diff < -0.035:
                            closing_frames = max(0, prev.closing_frames - 2)
                        else:
                            closing_frames = max(0, prev.closing_frames - 1)

                        if closing_speed > 1.2 and closing_frames >= 4:
                            ttc = distance_m / closing_speed

                        inst_vx = (bottom_cx - prev.cx) / track_dt
                        inst_vy = (bottom_cy - prev.cy) / track_dt
                        vx = cfg.ema_alpha_vel * inst_vx + (1.0 - cfg.ema_alpha_vel) * prev.vx
                        vy = cfg.ema_alpha_vel * inst_vy + (1.0 - cfg.ema_alpha_vel) * prev.vy
                        hazard_frames = prev.hazard_frames
                        cutin_frames = prev.cutin_frames
                    else:
                        scx, scy, sw, sh = raw_cx, raw_cy, raw_w, raw_h
                        sx1, sy1, sx2, sy2 = raw_x1, raw_y1, raw_x2, raw_y2
                        distance_m = self._geometry.estimate_hybrid_distance(
                            cls_id, sx1, sy1, sx2, sy2, frame_w, frame_h, focal_length
                        )
                        bottom_cx = scx
                        bottom_cy = sy2
                else:
                    scx, scy, sw, sh = raw_cx, raw_cy, raw_w, raw_h
                    sx1, sy1, sx2, sy2 = raw_x1, raw_y1, raw_x2, raw_y2
                    distance_m = self._geometry.estimate_hybrid_distance(
                        cls_id, sx1, sy1, sx2, sy2, frame_w, frame_h, focal_length
                    )
                    bottom_cx = scx
                    bottom_cy = sy2

                x1, y1, x2, y2 = (
                    int(round(sx1)),
                    int(round(sy1)),
                    int(round(sx2)),
                    int(round(sy2)),
                )
                box_w = max(1, x2 - x1)
                box_h = max(1, y2 - y1)
                box_area = box_w * box_h

                norm_vx = vx / max(1.0, float(frame_w))
                is_oncoming_left = (bottom_cx < frame_w * 0.42) and (norm_vx < -0.025)

                in_path = not is_oncoming_left and self._geometry.is_point_in_polygon(
                    (bottom_cx, bottom_cy), lane_poly
                )
                pred_cx = bottom_cx + vx * cfg.prediction_horizon_s
                pred_cy = bottom_cy + vy * cfg.prediction_horizon_s

                moving_towards_center = abs(pred_cx - lane_center_x) < abs(
                    bottom_cx - lane_center_x
                )
                instant_cut_in = (
                    ego_is_moving
                    and not in_path
                    and not is_oncoming_left
                    and cls_id in cfg.collision_hazard_classes
                    and abs(norm_vx) > 0.035
                    and moving_towards_center
                    and self._geometry.is_point_in_polygon((pred_cx, pred_cy), lane_poly)
                    and distance_m < cfg.cut_in_max_dist_m
                )

                if not ego_is_moving:
                    cutin_frames = 0
                elif instant_cut_in:
                    cutin_frames = min(10, cutin_frames + 2)
                else:
                    cutin_frames = max(0, cutin_frames - 1)
                will_enter_path = ego_is_moving and (cutin_frames >= 4)

                if cls_id in cfg.collision_hazard_classes and (in_path or will_enter_path):
                    if distance_m < closest_distance:
                        closest_distance = distance_m
                    if ttc is not None and ttc < closest_ttc:
                        closest_ttc = ttc

                depth_ratio = box_area / frame_area

                extra_tag = ""
                if cls_id == TRAFFIC_LIGHT_CLASS_ID:
                    tl_state = self._geometry.classify_traffic_light_color(
                        frame, x1, y1, x2, y2
                    )
                    if tl_state:
                        extra_tag = f" [{tl_state}]"
                        if (
                            ego_is_moving
                            and tl_state == "RED"
                            and distance_m < cfg.red_light_warn_dist_m
                        ):
                            stop_infra_warning = f"RED LIGHT AHEAD ({distance_m:.1f}m)"
                elif (
                    cls_id == STOP_SIGN_CLASS_ID
                    and ego_is_moving
                    and distance_m < cfg.stop_sign_warn_dist_m
                ):
                    stop_infra_warning = f"STOP SIGN AHEAD ({distance_m:.1f}m)"

                is_ttc_hazard = (
                    ego_is_moving
                    and ttc is not None
                    and ttc < ttc_threshold
                    and distance_m < collision_dist_threshold
                    and closing_speed > 1.8
                    and closing_frames >= 5
                )

                is_creep_hazard = ego_is_moving and (
                    distance_m < 2.8 or (depth_ratio > 0.18 and closing_speed > 0.8)
                )

                instant_collision_hazard = (
                    ego_is_moving
                    and cls_id in cfg.collision_hazard_classes
                    and in_path
                    and (is_ttc_hazard or is_creep_hazard)
                )

                if not ego_is_moving:
                    hazard_frames = 0
                elif instant_collision_hazard:
                    hazard_frames = min(12, hazard_frames + 2)
                else:
                    hazard_frames = max(0, hazard_frames - 1)
                is_collision_hazard = ego_is_moving and (
                    hazard_frames >= 4 if track_id is not None else instant_collision_hazard
                )

                if track_id is not None:
                    self._track_history[track_id] = TrackState(
                        scx=scx,
                        scy=scy,
                        sw=sw,
                        sh=sh,
                        dist=distance_m,
                        speed=closing_speed,
                        closing_frames=closing_frames,
                        hazard_frames=hazard_frames,
                        cutin_frames=cutin_frames,
                        cx=bottom_cx,
                        cy=bottom_cy,
                        vx=vx,
                        vy=vy,
                        time=now,
                    )

                if in_path and cls_id in cfg.collision_hazard_classes:
                    has_lead_in_lane = True

                class_name = cfg.target_classes[cls_id]
                if is_collision_hazard:
                    raw_collision_detected = True
                    box_color = (0, 0, 255)
                    thickness = 3
                    status_tag = " [COLLISION HAZARD]"
                elif will_enter_path:
                    raw_cut_in_msg = f"CUT-IN: {class_name.upper()} ({distance_m:.1f}m)"
                    box_color = (0, 69, 255)
                    thickness = 3
                    status_tag = " [CUT-IN]"
                elif in_path and cls_id in cfg.collision_hazard_classes:
                    if not ego_is_moving:
                        box_color = (0, 215, 255)
                        status_tag = " [STOPPED]"
                    else:
                        box_color = (0, 165, 255)
                        status_tag = " [IN LANE]"
                    thickness = 2
                else:
                    box_color = cfg.class_colors.get(cls_id, (0, 255, 0))
                    status_tag = ""
                    thickness = 2

                id_prefix = f"#{track_id} " if track_id is not None else ""
                ttc_suffix = (
                    f" | TTC:{ttc:.1f}s"
                    if (
                        ego_is_moving
                        and ttc is not None
                        and ttc < 5.0
                        and (in_path or will_enter_path)
                    )
                    else ""
                )
                label = (
                    f"{id_prefix}{class_name}{extra_tag} {conf:.2f} | "
                    f"{distance_m:.1f}m{ttc_suffix}{status_tag}"
                )

                new_visual_objects.append(
                    VisualObject(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        box_color=box_color,
                        thickness=thickness,
                        label=label,
                        is_collision_hazard=is_collision_hazard,
                        will_enter_path=will_enter_path,
                        bottom_cx=bottom_cx,
                        bottom_cy=bottom_cy,
                        pred_cx=pred_cx,
                        pred_cy=pred_cy,
                        vx=vx,
                        vy=vy,
                    )
                )

        if not ego_is_moving:
            self._collision_hold_frames = 0
            self._cut_in_hold_frames = 0
            self._last_cut_in_msg = None
        else:
            if raw_collision_detected:
                self._collision_hold_frames = 8
            else:
                self._collision_hold_frames = max(0, self._collision_hold_frames - 1)

            if raw_cut_in_msg is not None:
                self._cut_in_hold_frames = 6
                self._last_cut_in_msg = raw_cut_in_msg
            else:
                self._cut_in_hold_frames = max(0, self._cut_in_hold_frames - 1)

        collision_warning = ego_is_moving and (self._collision_hold_frames > 0)
        cut_in_warning = (
            self._last_cut_in_msg
            if (ego_is_moving and self._cut_in_hold_frames > 0)
            else None
        )

        self._cached_result = FrameTrackingResult(
            active_ids=active_ids,
            visual_objects=new_visual_objects,
            collision_warning=collision_warning,
            cut_in_warning=cut_in_warning,
            stop_infra_warning=stop_infra_warning,
            has_lead_in_lane=has_lead_in_lane,
            closest_distance=closest_distance,
            closest_ttc=closest_ttc,
        )
        return self._cached_result

    def predict_intermediate_frame(
        self,
        model: Any,
        dt: float,
        frame_w: int,
        frame_h: int,
    ) -> FrameTrackingResult:
        if getattr(model, "predictor", None) is not None and getattr(
            model.predictor, "trackers", None
        ):
            try:
                tracker = model.predictor.trackers[0]
                active_stracks = [
                    t for t in tracker.tracked_stracks if t.is_activated
                ]
                if active_stracks:
                    tracker.strack_pool.multi_predict(active_stracks)
            except (AttributeError, IndexError, RuntimeError):
                pass

        for obj in self._cached_result.visual_objects:
            dx = int(obj.vx * dt)
            dy = int(obj.vy * dt)
            obj.x1 = int(np.clip(obj.x1 + dx, 0, frame_w - 1))
            obj.y1 = int(np.clip(obj.y1 + dy, 0, frame_h - 1))
            obj.x2 = int(np.clip(obj.x2 + dx, 0, frame_w - 1))
            obj.y2 = int(np.clip(obj.y2 + dy, 0, frame_h - 1))
            obj.bottom_cx += dx
            obj.bottom_cy += dy
            obj.pred_cx += dx
            obj.pred_cy += dy

        return self._cached_result

    def prune_stale_tracks(self, active_ids: set[int], now: float) -> None:
        timeout = self._config.stale_track_timeout_s
        stale_ids = [
            tid
            for tid, state in self._track_history.items()
            if tid not in active_ids and (now - state.time) > timeout
        ]
        for tid in stale_ids:
            del self._track_history[tid]

    @staticmethod
    def draw_visual_objects(
        frame: np.ndarray,
        visual_objects: list[VisualObject],
    ) -> None:
        frame_h, frame_w = frame.shape[:2]
        for obj in visual_objects:
            if obj.will_enter_path:
                cv2.arrowedLine(
                    frame,
                    (int(obj.bottom_cx), int(obj.bottom_cy)),
                    (
                        int(np.clip(obj.pred_cx, 0, frame_w - 1)),
                        int(np.clip(obj.pred_cy, 0, frame_h - 1)),
                    ),
                    (0, 0, 255),
                    2,
                    tipLength=0.25,
                )

            cv2.rectangle(
                frame,
                (obj.x1, obj.y1),
                (obj.x2, obj.y2),
                obj.box_color,
                obj.thickness,
            )

            font_scale = 0.5
            font_thickness = 1
            (label_w, label_h), baseline = cv2.getTextSize(
                obj.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )

            label_y1 = max(0, obj.y1 - label_h - 8)
            cv2.rectangle(
                frame,
                (obj.x1, label_y1),
                (obj.x1 + label_w + 6, label_y1 + label_h + baseline + 4),
                obj.box_color,
                cv2.FILLED,
            )

            text_color = (
                (255, 255, 255)
                if (obj.is_collision_hazard or obj.will_enter_path)
                else (0, 0, 0)
            )
            cv2.putText(
                frame,
                obj.label,
                (obj.x1 + 3, label_y1 + label_h + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                font_thickness,
            )
