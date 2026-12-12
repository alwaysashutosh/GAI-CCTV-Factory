"""Unit tests for video input, preprocessing, and planar homography calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.calibration import (
    build_calibration_profile,
    load_calibration_profile,
    save_calibration_profile,
    uncalibrated_profile,
)
from src.preprocessing import build_roi_mask, point_in_roi, resize_frame, resolve_roi_polygon
from src.video_input import VideoReader, read_video_metadata


def test_calibration_homography_identity_and_perspective():
    img_pts = [(100, 1000), (400, 1000), (350, 200), (250, 200)]
    world_pts = [(0.0, 0.0), (0.3, 0.0), (0.3, 2.0), (0.0, 2.0)]
    prof = build_calibration_profile(img_pts, world_pts, notes="synthetic trapezoid")
    assert prof.calibrated is True

    # Corner round-trip accuracy
    for ip, wp in zip(img_pts, world_pts):
        x_m, y_m = prof.image_point_to_world(*ip)
        assert np.isclose(x_m, wp[0], atol=1e-4)
        assert np.isclose(y_m, wp[1], atol=1e-4)

    # Distance across bottom width should be 0.3m (30cm), length along left edge should be 2.0m (200cm)
    assert np.isclose(prof.displacement_m(img_pts[0], img_pts[1]), 0.3, atol=1e-4)
    assert np.isclose(prof.displacement_cm(img_pts[0], img_pts[1]), 30.0, atol=1e-2)
    assert np.isclose(prof.displacement_m(img_pts[0], img_pts[3]), 2.0, atol=1e-4)
    assert np.isclose(prof.displacement_cm(img_pts[0], img_pts[3]), 200.0, atol=1e-2)


def test_uncalibrated_profile_raises_on_world_conversion():
    prof = uncalibrated_profile("no physical ref")
    assert prof.calibrated is False
    with pytest.raises(RuntimeError):
        prof.image_point_to_world(100, 100)


def test_calibration_yaml_roundtrip(tmp_path: Path):
    img_pts = [(0, 0), (100, 0), (100, 200), (0, 200)]
    world_pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0)]
    prof = build_calibration_profile(img_pts, world_pts, notes="test")
    yml = tmp_path / "calib.yaml"
    save_calibration_profile(prof, yml)
    loaded = load_calibration_profile(yml)
    assert loaded.calibrated is True
    assert np.isclose(loaded.displacement_m((0, 0), (100, 200)), np.hypot(1.0, 2.0), atol=1e-4)


def test_roi_polygon_and_resize():
    poly = resolve_roi_polygon([[0.1, 0.9], [0.5, 0.9], [0.5, 0.2], [0.3, 0.2]], 1000, 1000)
    mask = build_roi_mask((1000, 1000, 3), poly)
    assert mask.shape == (1000, 1000)
    assert point_in_roi(350, 600, poly) is True
    assert point_in_roi(800, 600, poly) is False

    img = np.zeros((400, 800, 3), dtype=np.uint8)
    resized = resize_frame(img, 400)
    assert resized.shape == (200, 400, 3)


def test_video_reader_streams_monotonic_timestamps():
    sample = Path("data/videos/input/VID_20261211_162938795.mp4")
    if not sample.exists():
        pytest.skip("Sample video not present")
    meta = read_video_metadata(sample)
    assert meta.width == 808 and meta.height == 1070
    assert meta.fps > 0

    packets = []
    with VideoReader(sample, sample_interval=10, max_frames=5) as reader:
        for pkt in reader:
            packets.append(pkt)
    assert len(packets) == 5
    assert [p.frame_idx for p in packets] == [0, 10, 20, 30, 40]
    timestamps = [p.timestamp_s for p in packets]
    assert all(t2 > t1 for t1, t2 in zip(timestamps, timestamps[1:]))
