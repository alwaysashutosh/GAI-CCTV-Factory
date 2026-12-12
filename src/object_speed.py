"""Individual tracked-object speed estimation using planar homography and real timestamps."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.calibration import CalibrationProfile
from src.tracker import Track


@dataclass(frozen=True)
class ObjectSpeedEstimate:
    """Speed measurement for a single tracked object."""

    track_id: int
    speed: float | None
    unit: str  # "cm/s" when calibrated, "px/s" when uncalibrated
    is_calibrated: bool
    valid: bool
    status: str  # "ok", "insufficient_history", "unstable"


class ObjectSpeedEstimator:
    """Calculates smoothed individual object speeds from track position history and timestamps."""

    def __init__(
        self,
        calibration: CalibrationProfile,
        min_track_frames: int = 6,
        min_elapsed_s: float = 0.15,
        smoothing_window: int = 7,
        max_jump_m: float = 0.5,
        use_contact_point: bool = True,
    ) -> None:
        self.calibration = calibration
        self.min_track_frames = int(min_track_frames)
        self.min_elapsed_s = float(min_elapsed_s)
        self.smoothing_window = int(smoothing_window)
        self.max_jump_m = float(max_jump_m)
        self.use_contact_point = bool(use_contact_point)

        self._speed_buffers: dict[int, deque[float]] = {}
        self.latest_estimates: dict[int, ObjectSpeedEstimate] = {}

    def estimate(self, track: Track) -> ObjectSpeedEstimate:
        """Estimate speed for *track* using actual observation timestamps."""
        unit = "cm/s" if self.calibration.calibrated else "px/s"
        if len(track.history) < self.min_track_frames:
            est = ObjectSpeedEstimate(
                track_id=track.track_id,
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                valid=False,
                status="insufficient_history",
            )
            self.latest_estimates[track.track_id] = est
            return est

        # Use a short rolling window over history so speed reflects current motion, not stale stops
        window_obs = list(track.history)[-max(self.min_track_frames, self.smoothing_window) :]
        first = window_obs[0]
        last = window_obs[-1]
        dt = last.timestamp_s - first.timestamp_s

        if dt < self.min_elapsed_s:
            est = ObjectSpeedEstimate(
                track_id=track.track_id,
                speed=None,
                unit=unit,
                is_calibrated=self.calibration.calibrated,
                valid=False,
                status="insufficient_history",
            )
            self.latest_estimates[track.track_id] = est
            return est

        p1 = first.contact_xy if self.use_contact_point else first.center_xy
        p2 = last.contact_xy if self.use_contact_point else last.center_xy

        if self.calibration.calibrated:
            dist = self.calibration.displacement_cm(p1, p2)
            # Check for implausible single-step teleportation between last two frames
            if len(window_obs) >= 2:
                prev_obs = window_obs[-2]
                step_p1 = prev_obs.contact_xy if self.use_contact_point else prev_obs.center_xy
                step_dist_m = self.calibration.displacement_m(step_p1, p2)
                if step_dist_m > self.max_jump_m:
                    est = ObjectSpeedEstimate(
                        track_id=track.track_id,
                        speed=None,
                        unit=unit,
                        is_calibrated=True,
                        valid=False,
                        status="unstable",
                    )
                    self.latest_estimates[track.track_id] = est
                    return est
        else:
            dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))

        raw_speed = dist / dt
        buf = self._speed_buffers.setdefault(track.track_id, deque(maxlen=self.smoothing_window))
        buf.append(raw_speed)
        smoothed = float(np.median(buf))

        est = ObjectSpeedEstimate(
            track_id=track.track_id,
            speed=smoothed,
            unit=unit,
            is_calibrated=self.calibration.calibrated,
            valid=True,
            status="ok",
        )
        self.latest_estimates[track.track_id] = est
        return est

    def update_all(self, tracks: list[Track]) -> dict[int, ObjectSpeedEstimate]:
        """Compute speed estimates for all active tracks."""
        out: dict[int, ObjectSpeedEstimate] = {}
        for trk in tracks:
            out[trk.track_id] = self.estimate(trk)
        return out
