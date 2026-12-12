"""Independent conveyor belt speed estimator (never substitutes object speed)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.calibration import CalibrationProfile
from src.detector import Detection
from src.preprocessing import CameraMotionEstimate


@dataclass(frozen=True)
class BeltSpeedEstimate:
    """Independent conveyor belt speed measurement and confidence report."""

    speed: float | None
    unit: str  # "cm/s" if calibrated, "px/s" if uncalibrated
    is_calibrated: bool
    state: str  # "RUNNING", "SLOWING", "STOPPED", "UNAVAILABLE", "LOW_CONFIDENCE"
    confidence: float  # [0.0, 1.0]
    tracked_features: int
    inlier_ratio: float
    reason: str


class BeltSpeedEstimator:
    """Estimates conveyor belt surface motion independently of carried objects.

    Masks out detected objects and tracks belt surface features (scuffs, edges, bolted splices)
    or an explicit belt marker via forward-backward checked Lucas-Kanade optical flow.
    """

    def __init__(
        self,
        roi_mask: np.ndarray,
        belt_axis_px: tuple[tuple[float, float], tuple[float, float]],
        calibration: CalibrationProfile,
        object_mask_padding_px: int = 12,
        min_features: int = 12,
        min_inlier_ratio: float = 0.55,
        stopped_speed_px_s: float = 3.0,
        stopped_speed_m_s: float = 0.02,
        slowing_ratio_thresh: float = 0.65,
        smoothing_window: int = 10,
        fb_max_error_px: float = 1.5,
    ) -> None:
        self.roi_mask = roi_mask
        self.calibration = calibration
        self.object_mask_padding_px = int(object_mask_padding_px)
        self.min_features = int(min_features)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.stopped_speed_px_s = float(stopped_speed_px_s)
        self.stopped_speed_m_s = float(stopped_speed_m_s)
        self.slowing_ratio_thresh = float(slowing_ratio_thresh)
        self.fb_max_error_px = float(fb_max_error_px)

        p_start = np.asarray(belt_axis_px[0], dtype=np.float64)
        p_end = np.asarray(belt_axis_px[1], dtype=np.float64)
        axis = p_end - p_start
        norm = float(np.linalg.norm(axis))
        self.belt_unit_vec = axis / norm if norm > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)

        self._prev_gray: np.ndarray | None = None
        self._prev_ts: float | None = None
        self._prev_obj_mask: np.ndarray | None = None
        self._speed_history: deque[float] = deque(maxlen=smoothing_window)
        self._running_baseline: float | None = None

    def _build_belt_only_mask(self, detections: Sequence[Detection]) -> np.ndarray:
        """Return ROI mask with detected object bounding boxes masked out."""
        mask = self.roi_mask.copy()
        h, w = mask.shape[:2]
        pad = self.object_mask_padding_px
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            ix1 = max(0, int(np.floor(x1)) - pad)
            iy1 = max(0, int(np.floor(y1)) - pad)
            ix2 = min(w, int(np.ceil(x2)) + pad)
            iy2 = min(h, int(np.ceil(y2)) + pad)
            cv2.rectangle(mask, (ix1, iy1), (ix2, iy2), 0, -1)
        return mask

    def update(
        self,
        gray: np.ndarray,
        timestamp_s: float,
        detections: Sequence[Detection],
        camera_motion: CameraMotionEstimate | None = None,
    ) -> BeltSpeedEstimate:
        """Estimate belt speed between the previous frame and *gray*."""
        unit = "cm/s" if self.calibration.calibrated else "px/s"
        curr_belt_mask = self._build_belt_only_mask(detections)

        if self._prev_gray is None or self._prev_ts is None:
            self._prev_gray = gray
            self._prev_ts = timestamp_s
            self._prev_obj_mask = curr_belt_mask
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="UNAVAILABLE",
                confidence=0.0,
                tracked_features=0,
                inlier_ratio=0.0,
                reason="Initializing first frame.",
            )

        dt = timestamp_s - self._prev_ts
        if dt <= 1e-5:
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="UNAVAILABLE",
                confidence=0.0,
                tracked_features=0,
                inlier_ratio=0.0,
                reason="Non-positive timestamp delta.",
            )

        if camera_motion is not None and not camera_motion.is_stable:
            self._prev_gray = gray
            self._prev_ts = timestamp_s
            self._prev_obj_mask = curr_belt_mask
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="LOW_CONFIDENCE",
                confidence=0.0,
                tracked_features=0,
                inlier_ratio=0.0,
                reason=f"Camera unstable (shift={camera_motion.shift_px:.2f}px).",
            )

        # Intersect previous and current unoccupied belt masks so features never originate on objects
        search_mask = self._prev_obj_mask if self._prev_obj_mask is not None else curr_belt_mask
        pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=120,
            qualityLevel=0.02,
            minDistance=8,
            mask=search_mask,
        )

        prev_gray = self._prev_gray
        self._prev_gray = gray
        self._prev_ts = timestamp_s
        self._prev_obj_mask = curr_belt_mask

        if pts is None or len(pts) < self.min_features:
            n_pts = 0 if pts is None else len(pts)
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="LOW_CONFIDENCE",
                confidence=0.0,
                tracked_features=n_pts,
                inlier_ratio=0.0,
                reason=f"Insufficient belt surface features ({n_pts} < {self.min_features}).",
            )

        nxt, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=3
        )
        if nxt is None or st_fwd is None:
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="LOW_CONFIDENCE",
                confidence=0.0,
                tracked_features=0,
                inlier_ratio=0.0,
                reason="Optical flow failed.",
            )

        back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray, prev_gray, nxt, None, winSize=(21, 21), maxLevel=3
        )
        fb_err = np.linalg.norm(pts.reshape(-1, 2) - back.reshape(-1, 2), axis=1)
        valid = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err <= self.fb_max_error_px)

        good_prev = pts[valid].reshape(-1, 2)
        good_nxt = nxt[valid].reshape(-1, 2)

        # Keep only points whose destinations also lie in the unoccupied belt mask
        h, w = curr_belt_mask.shape[:2]
        in_mask = []
        for x, y in good_nxt:
            ix, iy = int(round(x)), int(round(y))
            in_mask.append(0 <= ix < w and 0 <= iy < h and curr_belt_mask[iy, ix] > 0)
        in_mask_arr = np.asarray(in_mask, dtype=bool)
        good_prev = good_prev[in_mask_arr]
        good_nxt = good_nxt[in_mask_arr]

        if len(good_prev) < self.min_features:
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="LOW_CONFIDENCE",
                confidence=0.1,
                tracked_features=len(good_prev),
                inlier_ratio=0.0,
                reason=f"Too few FB-verified belt features ({len(good_prev)} < {self.min_features}).",
            )

        deltas = good_nxt - good_prev
        if camera_motion is not None:
            deltas = deltas - np.array([[camera_motion.dx_px, camera_motion.dy_px]], dtype=np.float64)

        if self.calibration.calibrated:
            w_prev = self.calibration.image_to_world_cm(good_prev)
            w_nxt = self.calibration.image_to_world_cm(good_prev + deltas)
            w_deltas = w_nxt - w_prev
            med_world = np.median(w_deltas, axis=0)
            residuals = np.linalg.norm(w_deltas - med_world, axis=1)
            tol = max(0.8, 0.35 * float(np.linalg.norm(med_world)))
            inliers = residuals <= tol
            inlier_ratio = float(np.mean(inliers))
        else:
            # Consensus check around median pixel displacement vector
            med_vec = np.median(deltas, axis=0)
            residuals = np.linalg.norm(deltas - med_vec, axis=1)
            tol = max(1.0, 0.35 * float(np.linalg.norm(med_vec)))
            inliers = residuals <= tol
            inlier_ratio = float(np.mean(inliers))

        if inlier_ratio < self.min_inlier_ratio:
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                state="LOW_CONFIDENCE",
                confidence=round(inlier_ratio * 0.5, 3),
                tracked_features=len(good_prev),
                inlier_ratio=round(inlier_ratio, 3),
                reason=f"Low motion consensus (inlier_ratio={inlier_ratio:.2f}).",
            )

        inlier_prev = good_prev[inliers]
        inlier_nxt = good_prev[inliers] + deltas[inliers]

        if self.calibration.calibrated:
            w_prev = self.calibration.image_to_world_cm(inlier_prev)
            w_nxt = self.calibration.image_to_world_cm(inlier_nxt)
            # Magnitude of median world displacement in cm/s
            world_deltas = w_nxt - w_prev
            med_world = np.median(world_deltas, axis=0)
            instant_speed = float(np.linalg.norm(med_world) / dt)
            stopped_thresh = self.stopped_speed_m_s * 100.0
        else:
            # Project onto belt axis so lateral noise isn't mistaken for belt travel
            proj = deltas[inliers] @ self.belt_unit_vec
            med_proj = float(np.median(proj))
            instant_speed = abs(med_proj) / dt
            stopped_thresh = self.stopped_speed_px_s

        self._speed_history.append(instant_speed)
        smoothed = float(np.median(self._speed_history))

        if smoothed <= stopped_thresh:
            state = "STOPPED"
        else:
            if self._running_baseline is None:
                self._running_baseline = smoothed
            else:
                # Slowly adapt running baseline on steady speeds
                if smoothed >= self._running_baseline * self.slowing_ratio_thresh:
                    self._running_baseline = 0.9 * self._running_baseline + 0.1 * smoothed

            if self._running_baseline and smoothed < self._running_baseline * self.slowing_ratio_thresh:
                state = "SLOWING"
            else:
                state = "RUNNING"

        confidence = float(min(1.0, 0.5 * inlier_ratio + 0.5 * min(1.0, len(good_prev) / (2.0 * self.min_features))))
        return BeltSpeedEstimate(
            speed=smoothed,
            unit=unit,
            is_calibrated=self.calibration.calibrated,
            state=state,
            confidence=round(confidence, 3),
            tracked_features=int(len(good_prev)),
            inlier_ratio=round(inlier_ratio, 3),
            reason="ok",
        )
