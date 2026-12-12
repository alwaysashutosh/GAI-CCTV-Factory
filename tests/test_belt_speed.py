"""Unit tests for independent conveyor belt speed estimation."""

from __future__ import annotations

import cv2
import numpy as np

from src.belt_speed import BeltSpeedEstimator
from src.calibration import build_calibration_profile, uncalibrated_profile
from src.detector import Detection
from src.preprocessing import CameraMotionEstimate


def _textured_belt(h: int = 400, w: int = 300, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w), 140, dtype=np.uint8)
    # Add deterministic surface speckles/scuffs that move with the belt
    for _ in range(180):
        x = int(rng.integers(20, w - 20))
        y = int(rng.integers(0, h))
        r = int(rng.integers(2, 5))
        val = int(rng.integers(40, 220))
        cv2.circle(base, (x, y), r, val, -1)
    return base


def test_belt_speed_tracks_moving_and_stopped_belt_without_object_leakage():
    h, w = 400, 300
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[20:380, 40:260] = 255

    # 100 px = 1.0 m -> 4 px/frame @ 10 fps = 40 px/s = 0.40 m/s
    calib = build_calibration_profile(
        [(0, h), (w, h), (w, 0), (0, 0)],
        [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (0.0, 4.0)],
    )
    est = BeltSpeedEstimator(
        roi_mask=roi_mask,
        belt_axis_px=((150, 380), (150, 20)),
        calibration=calib,
        min_features=12,
        smoothing_window=5,
    )

    belt_tex = _textured_belt(h * 2, w, seed=7)

    # Simulate belt moving upward 4 px per 0.1s step (0.40 m/s)
    last_res = None
    for step in range(8):
        offset = step * 4
        frame = belt_tex[offset : offset + h].copy()
        last_res = est.update(frame, timestamp_s=step * 0.1, detections=[])

    assert last_res is not None
    assert last_res.state == "RUNNING"
    assert last_res.is_calibrated is True
    assert last_res.unit == "cm/s"
    assert last_res.speed is not None and np.isclose(last_res.speed, 40.0, atol=5.0)

    # Now STOP the belt, while placing a moving object inside a Detection box!
    # The belt estimator must mask out the moving object and report STOPPED (not object speed!).
    stopped_base = belt_tex[28:28 + h].copy()
    for step in range(8, 16):
        frame = stopped_base.copy()
        obj_y = 320 - (step - 8) * 15
        cv2.rectangle(frame, (110, obj_y - 30), (190, obj_y + 30), 20, -1)
        det = Detection(
            xyxy=(110.0, float(obj_y - 30), 190.0, float(obj_y + 30)),
            confidence=0.9,
            class_id=0,
            class_name="box",
            center_xy=(150.0, float(obj_y)),
            contact_xy=(150.0, float(obj_y + 30)),
        )
        last_res = est.update(frame, timestamp_s=step * 0.1, detections=[det])

    assert last_res is not None
    assert last_res.state == "STOPPED"
    assert last_res.speed is not None and last_res.speed < 3.0


def test_featureless_plain_belt_reports_low_confidence():
    h, w = 300, 200
    roi_mask = np.full((h, w), 255, dtype=np.uint8)
    est = BeltSpeedEstimator(
        roi_mask=roi_mask,
        belt_axis_px=((100, 280), (100, 20)),
        calibration=uncalibrated_profile(),
        min_features=12,
    )
    blank = np.full((h, w), 128, dtype=np.uint8)
    est.update(blank, 0.0, [])
    res = est.update(blank, 0.1, [])
    assert res.state == "LOW_CONFIDENCE"
    assert res.speed is None


def test_unstable_camera_reports_low_confidence():
    h, w = 400, 300
    roi_mask = np.full((h, w), 255, dtype=np.uint8)
    est = BeltSpeedEstimator(
        roi_mask=roi_mask,
        belt_axis_px=((150, 380), (150, 20)),
        calibration=uncalibrated_profile(),
    )
    tex = _textured_belt(h, w)
    est.update(tex, 0.0, [])
    res = est.update(tex, 0.1, [], camera_motion=CameraMotionEstimate(15.0, 12.0, 9.0, False, 30))
    assert res.state == "LOW_CONFIDENCE"
    assert res.speed is None
