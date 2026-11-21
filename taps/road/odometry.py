"""Host vehicle ego-motion estimation via Lucas-Kanade sparse optical flow."""

from __future__ import annotations

import cv2
import numpy as np

from taps.config.settings import EGO_GRID_POINTS, RoadConfig


class VisualOdometry:
    """
    Estimates whether the host vehicle is moving or stopped by tracking
    sparse optical flow on lower-left and lower-right road asphalt patches.
    """

    def __init__(self, config: RoadConfig) -> None:
        self._config = config
        self._prev_road_gray: np.ndarray | None = None
        self._smoothed_ego_flow: float = 0.0

    def reset(self) -> None:
        self._prev_road_gray = None
        self._smoothed_ego_flow = 0.0

    def update(self, frame: np.ndarray) -> bool:
        frame_h, frame_w = frame.shape[:2]
        roi_y1 = int(frame_h * 0.85)
        roi_y2 = int(frame_h * 0.98)

        left_patch = frame[roi_y1:roi_y2, int(frame_w * 0.05) : int(frame_w * 0.23)]
        right_patch = frame[roi_y1:roi_y2, int(frame_w * 0.77) : int(frame_w * 0.95)]

        left_gray = cv2.resize(cv2.cvtColor(left_patch, cv2.COLOR_BGR2GRAY), (50, 60))
        right_gray = cv2.resize(cv2.cvtColor(right_patch, cv2.COLOR_BGR2GRAY), (50, 60))
        road_gray_small = np.hstack((left_gray, right_gray))

        if self._prev_road_gray is not None:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_road_gray,
                road_gray_small,
                EGO_GRID_POINTS,
                None,
                winSize=(15, 15),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
            )
            good_next = next_pts[status == 1]
            good_orig = EGO_GRID_POINTS[status == 1]
            if len(good_next) >= 4:
                flow_mag = float(
                    np.median(
                        np.hypot(
                            good_next[:, 0] - good_orig[:, 0],
                            good_next[:, 1] - good_orig[:, 1],
                        )
                    )
                )
                self._smoothed_ego_flow = 0.7 * self._smoothed_ego_flow + 0.3 * flow_mag
            else:
                self._smoothed_ego_flow = 0.7 * self._smoothed_ego_flow
        else:
            self._smoothed_ego_flow = 0.0

        self._prev_road_gray = road_gray_small
        return self._smoothed_ego_flow > self._config.ego_flow_moving_threshold
