"""Unit tests for Phase 2 preprocessing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocessing import (
    apply_gaussian_blur,
    preprocess_image,
    resize_preserving_aspect,
    save_preprocessing_visualizations,
    validate_bgr_image,
)


def test_validate_bgr_image_rejects_empty_and_wrong_channels() -> None:
    with pytest.raises(ValueError):
        validate_bgr_image(np.array([], dtype=np.uint8))

    gray = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        validate_bgr_image(gray)


def test_resize_preserving_aspect() -> None:
    large = np.zeros((1000, 2000, 3), dtype=np.uint8)
    resized, scale = resize_preserving_aspect(large, max_side=1000)
    assert resized.shape == (500, 1000, 3)
    assert scale == pytest.approx(0.5)

    small = np.zeros((300, 400, 3), dtype=np.uint8)
    kept, scale_kept = resize_preserving_aspect(small, max_side=1000)
    assert kept.shape == (300, 400, 3)
    assert scale_kept == 1.0


def test_apply_gaussian_blur_rejects_even_kernel() -> None:
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        apply_gaussian_blur(img, kernel_size=(4, 4))


def test_preprocess_image_keeps_original_unchanged_and_saves_outputs(tmp_path: Path) -> None:
    # Draw a bright orange circle on a white background
    bgr = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.circle(bgr, (160, 120), 50, (0, 140, 255), -1)
    snapshot = bgr.copy()

    result = preprocess_image(bgr, max_side=160, kernel_size=(5, 5), include_lab=True)

    # Original input array must stay intact and unchanged
    assert np.array_equal(bgr, snapshot)
    assert np.array_equal(result.original_bgr, snapshot)
    assert result.original_size == (320, 240)
    assert result.processed_size == (160, 120)
    assert result.scale_factor == pytest.approx(0.5)
    assert result.hsv.shape == (120, 160, 3)
    assert result.lab is not None and result.lab.shape == (120, 160, 3)
    assert int(result.hsv[:, :, 0].max()) <= 179

    saved = save_preprocessing_visualizations(result, stem="test_sample", output_dir=tmp_path)
    assert set(saved.keys()) == {"original", "blurred", "hsv_vis", "lab_vis"}
    for out_path in saved.values():
        assert out_path.exists()
        loaded = cv2.imread(str(out_path))
        assert loaded is not None and loaded.size > 0
