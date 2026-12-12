"""Unit tests for Phase 4 morphological mask cleaning."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.segmentation import (
    SegmentationMasks,
    clean_binary_mask,
    clean_segmentation_masks,
    compute_relative_kernel_size,
    count_mask_components,
    save_morphology_comparison,
)


def test_compute_relative_kernel_size_is_odd_and_clamped() -> None:
    assert compute_relative_kernel_size((475, 740), ratio=0.007, min_size=3, max_size=9) == 3
    assert compute_relative_kernel_size((729, 1280), ratio=0.007, min_size=3, max_size=9) == 5
    # 960 * 0.012 = 11.52 -> rounds to 12 (even) -> bumps up to odd 13
    assert compute_relative_kernel_size((960, 1280), ratio=0.012, min_size=5, max_size=13) == 13
    k_large = compute_relative_kernel_size((4000, 4000), ratio=0.02, min_size=3, max_size=13)
    assert k_large == 13 and k_large % 2 == 1


def test_opening_removes_noise_and_closing_fills_interior_holes() -> None:
    mask = np.zeros((220, 220), dtype=np.uint8)
    # Main fruit disc with a small 3px interior hole
    cv2.circle(mask, (110, 110), 45, 255, -1)
    cv2.circle(mask, (110, 110), 2, 0, -1)
    # Isolated 2x2 noise speck far from the fruit
    mask[20:22, 20:22] = 255

    raw_cc, raw_tiny = count_mask_components(mask)
    assert raw_cc == 2
    assert raw_tiny == 1

    cleaned = clean_binary_mask(mask, open_kernel_size=5, close_kernel_size=7)
    clean_cc, clean_tiny = count_mask_components(cleaned)
    assert clean_cc == 1
    assert clean_tiny == 0
    assert cleaned[110, 110] == 255  # interior hole filled


def test_adjacent_separated_fruits_are_not_merged() -> None:
    mask = np.zeros((240, 320), dtype=np.uint8)
    # Two separated fruits with a 14-pixel gap (> close_kernel_size=9)
    cv2.circle(mask, (90, 120), 40, 255, -1)
    cv2.circle(mask, (184, 120), 40, 255, -1)

    cleaned = clean_binary_mask(mask, open_kernel_size=5, close_kernel_size=9)
    cc_count, _ = count_mask_components(cleaned)
    assert cc_count == 2


def test_clean_segmentation_masks_and_save_comparison(tmp_path: Path) -> None:
    apple = np.zeros((200, 300), dtype=np.uint8)
    orange = np.zeros((200, 300), dtype=np.uint8)
    cv2.circle(apple, (80, 100), 35, 255, -1)
    apple[15:17, 15:17] = 255
    cv2.circle(orange, (220, 100), 35, 255, -1)

    raw = SegmentationMasks(
        apple_mask=apple,
        orange_mask=orange,
        combined_mask=cv2.bitwise_or(apple, orange),
        overlap_mask=cv2.bitwise_and(apple, orange),
    )
    cleaned = clean_segmentation_masks(raw)
    assert count_mask_components(cleaned.apple_mask)[0] == 1
    assert count_mask_components(cleaned.orange_mask)[0] == 1

    saved = save_morphology_comparison(
        raw,
        cleaned,
        stem="unit",
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "morph",
    )
    assert saved["cleaned_apple_mask"].exists()
    assert saved["cleaned_orange_mask"].exists()
    assert saved["cleaned_combined_mask"].exists()
    assert saved["comparison"].exists()
