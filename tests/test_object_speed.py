"""Unit tests for calibrated and uncalibrated individual object speed estimation."""

from __future__ import annotations

from collections import deque

import numpy as np

from src.calibration import build_calibration_profile, uncalibrated_profile
from src.object_speed import ObjectSpeedEstimator
from src.tracker import Track, TrackObservation


def _make_track(track_id: int, points_and_times: list[tuple[float, float, float]]) -> Track:
    hist = deque()
    for idx, (x, y, ts) in enumerate(points_and_times):
        hist.append(
            TrackObservation(
                frame_idx=idx,
                timestamp_s=ts,
                xyxy=(x - 15, y - 30, x + 15, y),
                center_xy=(x, y - 15),
                contact_xy=(x, y),
                confidence=0.9,
                class_id=0,
                class_name="jar",
            )
        )
    last = hist[-1]
    return Track(
        track_id=track_id,
        xyxy=last.xyxy,
        center_xy=last.center_xy,
        contact_xy=last.contact_xy,
        confidence=0.9,
        class_id=0,
        class_name="jar",
        age=len(hist),
        hits=len(hist),
        time_since_update=0,
        history=hist,
    )


def test_calibrated_object_speed_uses_real_timestamps():
    # 100 px/m scale: (0, 500)->(0,0m), (500,500)->(5,0m), (500,0)->(5,5m), (0,0)->(0,5m)
    calib = build_calibration_profile(
        [(0, 500), (500, 500), (500, 0), (0, 0)],
        [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)],
    )
    est = ObjectSpeedEstimator(calib, min_track_frames=5, min_elapsed_s=0.1, smoothing_window=5)

    # Moving 0.5 m/s = 50 cm/s = 50 px/s upward (y decreases), irregular timestamps
    pts = [(250.0, 400.0 - 50.0 * t, t) for t in [0.0, 0.04, 0.10, 0.15, 0.22, 0.30]]
    trk = _make_track(1, pts)
    res = est.estimate(trk)
    assert res.valid is True
    assert res.is_calibrated is True
    assert res.unit == "cm/s"
    assert res.speed is not None and np.isclose(res.speed, 50.0, atol=2.0)


def test_uncalibrated_object_speed_reports_px_per_sec():
    est = ObjectSpeedEstimator(uncalibrated_profile(), min_track_frames=4, min_elapsed_s=0.1)
    pts = [(100.0, 400.0 - 120.0 * t, t) for t in [0.0, 0.1, 0.2, 0.3, 0.4]]
    res = est.estimate(_make_track(2, pts))
    assert res.valid is True
    assert res.is_calibrated is False
    assert res.unit == "px/s"
    assert res.speed is not None and np.isclose(res.speed, 120.0, atol=2.0)


def test_short_or_teleporting_track_is_rejected():
    calib = build_calibration_profile(
        [(0, 500), (500, 500), (500, 0), (0, 0)],
        [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)],
    )
    est = ObjectSpeedEstimator(calib, min_track_frames=6, max_jump_m=0.4)

    short_trk = _make_track(3, [(100.0, 300.0, 0.0), (100.0, 290.0, 0.1)])
    assert est.estimate(short_trk).valid is False

    jump_pts = [(100.0, 400.0, 0.0), (100.0, 398.0, 0.1), (100.0, 396.0, 0.2),
                (100.0, 394.0, 0.3), (100.0, 392.0, 0.4), (100.0, 200.0, 0.5)]  # 1.92m jump
    res_jump = est.estimate(_make_track(4, jump_pts))
    assert res_jump.valid is False
    assert res_jump.status == "unstable"
