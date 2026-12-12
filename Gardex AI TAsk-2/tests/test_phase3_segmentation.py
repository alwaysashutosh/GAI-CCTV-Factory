"""Unit tests for Phase 3 colour mask segmentation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import preprocess_image
from src.segmentation import create_colour_masks, save_segmentation_masks


def _make_hsv_canvas(height: int = 160, width: int = 240) -> np.ndarray:
    """Create a white BGR image for controlled synthetic colour mask tests."""
    return np.full((height, width, 3), 255, dtype=np.uint8)


def test_plain_white_and_dark_backgrounds_produce_empty_masks() -> None:
    white_bgr = _make_hsv_canvas()
    white_masks = create_colour_masks(preprocess_image(white_bgr))
    assert int(white_masks.combined_mask.sum()) == 0

    # Dark blue-tinted background (high S, very low V) should also be excluded
    dark_hsv = np.full((120, 120, 3), (110, 100, 20), dtype=np.uint8)
    dark_bgr = cv2.cvtColor(dark_hsv, cv2.COLOR_HSV2BGR)
    dark_masks = create_colour_masks(preprocess_image(dark_bgr))
    assert int(dark_masks.combined_mask.sum()) == 0


def test_red_wraparound_and_orange_masks_dimensions_and_separation() -> None:
    hsv = np.zeros((180, 300, 3), dtype=np.uint8)
    # White background: S=0, V=255
    hsv[:, :, 2] = 255
    # Low-hue red patch (H=3), high-hue red patch (H=174), and orange patch (H=16)
    cv2.circle(hsv, (60, 90), 30, (3, 210, 200), -1)
    cv2.circle(hsv, (150, 90), 30, (174, 210, 200), -1)
    cv2.circle(hsv, (240, 90), 30, (16, 220, 230), -1)

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    prep = preprocess_image(bgr, max_side=None, kernel_size=(3, 3))
    masks = create_colour_masks(prep)

    assert masks.apple_mask.shape == (180, 300)
    assert masks.orange_mask.shape == (180, 300)
    assert masks.combined_mask.shape == (180, 300)
    assert set(np.unique(masks.combined_mask)).issubset({0, 255})

    # Both red wrap-around circles must appear in apple_mask
    assert masks.apple_mask[90, 60] == 255
    assert masks.apple_mask[90, 150] == 255
    assert masks.orange_mask[90, 60] == 0
    assert masks.orange_mask[90, 150] == 0

    # Orange circle must appear in orange_mask and not apple_mask
    assert masks.orange_mask[90, 240] == 255
    assert masks.apple_mask[90, 240] == 0


def test_green_apple_and_lab_options_and_saving(tmp_path: Path) -> None:
    hsv = np.zeros((140, 220, 3), dtype=np.uint8)
    hsv[:, :, 2] = 255
    cv2.circle(hsv, (60, 70), 28, (38, 170, 200), -1)   # green apple
    cv2.circle(hsv, (160, 70), 28, (175, 200, 190), -1)  # red apple
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    prep = preprocess_image(bgr, max_side=None, kernel_size=(3, 3))
    baseline = create_colour_masks(prep, include_green_apples=False)
    with_green = create_colour_masks(prep, include_green_apples=True, use_lab_refinement=False)

    assert baseline.apple_mask[70, 60] == 0
    assert with_green.apple_mask[70, 60] == 255
    assert with_green.apple_mask[70, 160] == 255

    saved = save_segmentation_masks(
        with_green,
        stem="unit",
        bgr_for_overlay=prep.resized_bgr,
        masks_dir=tmp_path / "masks",
        overlay_dir=tmp_path / "overlays",
    )
    assert (tmp_path / "masks" / "apple_mask_unit.png").exists()
    assert (tmp_path / "masks" / "orange_mask_unit.png").exists()
    assert (tmp_path / "masks" / "combined_mask_unit.png").exists()
    assert saved["overlay"].exists()
