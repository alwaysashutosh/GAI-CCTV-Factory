"""Phase 3: Classical colour-space segmentation for apple and orange pixel masks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.config import (
    APPLE_GREEN_HSV_RANGES,
    APPLE_RED_HSV_RANGES,
    APPLE_RED_LAB_RANGE,
    INCLUDE_GREEN_APPLE_MASK,
    MASKS_DIR,
    ORANGE_HSV_RANGES,
    ORANGE_LAB_RANGE,
    SEGMENTATION_INTERMEDIATE_DIR,
    USE_LAB_REFINEMENT,
)
from src.image_io import save_image
from src.preprocessing import PreprocessedImage

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]
LabRange = tuple[tuple[int, int, int], tuple[int, int, int]]


@dataclass(frozen=True)
class SegmentationMasks:
    """Binary uint8 masks (0 or 255) produced by colour thresholding."""

    apple_mask: np.ndarray
    orange_mask: np.ndarray
    combined_mask: np.ndarray
    overlap_mask: np.ndarray


def build_range_mask(image: np.ndarray, ranges: Sequence[HsvRange]) -> np.ndarray:
    """Combine one or more OpenCV inRange masks with logical OR."""
    if image is None or image.size == 0:
        raise ValueError("Input image for thresholding must not be empty.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel image, got shape {image.shape}.")
    if not ranges:
        return np.zeros(image.shape[:2], dtype=np.uint8)

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        low_arr = np.array(lower, dtype=np.uint8)
        high_arr = np.array(upper, dtype=np.uint8)
        part = cv2.inRange(image, low_arr, high_arr)
        mask = cv2.bitwise_or(mask, part)
    return mask


def create_colour_masks(
    preprocessed: PreprocessedImage,
    apple_hsv_ranges: Sequence[HsvRange] = APPLE_RED_HSV_RANGES,
    orange_hsv_ranges: Sequence[HsvRange] = ORANGE_HSV_RANGES,
    include_green_apples: bool = INCLUDE_GREEN_APPLE_MASK,
    apple_green_hsv_ranges: Sequence[HsvRange] = APPLE_GREEN_HSV_RANGES,
    use_lab_refinement: bool = USE_LAB_REFINEMENT,
    apple_lab_range: LabRange = APPLE_RED_LAB_RANGE,
    orange_lab_range: LabRange = ORANGE_LAB_RANGE,
) -> SegmentationMasks:
    """Create raw apple, orange, and combined binary masks from HSV (and optional LAB)."""
    hsv = preprocessed.hsv
    apple_mask = build_range_mask(hsv, apple_hsv_ranges)
    orange_mask = build_range_mask(hsv, orange_hsv_ranges)

    if use_lab_refinement and preprocessed.lab is not None:
        apple_lab_mask = build_range_mask(preprocessed.lab, [apple_lab_range])
        orange_lab_mask = build_range_mask(preprocessed.lab, [orange_lab_range])
        apple_mask = cv2.bitwise_and(apple_mask, apple_lab_mask)
        orange_mask = cv2.bitwise_and(orange_mask, orange_lab_mask)

    if include_green_apples:
        green_mask = build_range_mask(hsv, apple_green_hsv_ranges)
        apple_mask = cv2.bitwise_or(apple_mask, green_mask)

    combined_mask = cv2.bitwise_or(apple_mask, orange_mask)
    overlap_mask = cv2.bitwise_and(apple_mask, orange_mask)
    return SegmentationMasks(
        apple_mask=apple_mask,
        orange_mask=orange_mask,
        combined_mask=combined_mask,
        overlap_mask=overlap_mask,
    )


def render_mask_overlay(bgr: np.ndarray, masks: SegmentationMasks) -> np.ndarray:
    """Render a side-by-side BGR visual showing apple (red), orange (amber), and overlap (cyan)."""
    overlay = bgr.copy()
    apple_only = (masks.apple_mask > 0) & (masks.orange_mask == 0)
    orange_only = (masks.orange_mask > 0) & (masks.apple_mask == 0)
    both = masks.overlap_mask > 0

    tint = overlay.copy()
    tint[apple_only] = (0, 0, 255)
    tint[orange_only] = (0, 165, 255)
    tint[both] = (255, 255, 0)
    blended = cv2.addWeighted(bgr, 0.45, tint, 0.55, 0.0)

    cv2.putText(
        blended,
        "Red=Apple mask | Orange=Orange mask | Cyan=Both",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return cv2.hconcat([bgr, blended])


def save_segmentation_masks(
    masks: SegmentationMasks,
    stem: str,
    bgr_for_overlay: np.ndarray | None = None,
    masks_dir: str | Path = MASKS_DIR,
    overlay_dir: str | Path = SEGMENTATION_INTERMEDIATE_DIR,
) -> dict[str, Path]:
    """Save apple, orange, and combined masks (and optional visual overlay)."""
    out_masks = Path(masks_dir)
    saved: dict[str, Path] = {
        "apple_mask": save_image(out_masks / f"apple_mask_{stem}.png", masks.apple_mask),
        "orange_mask": save_image(out_masks / f"orange_mask_{stem}.png", masks.orange_mask),
        "combined_mask": save_image(out_masks / f"combined_mask_{stem}.png", masks.combined_mask),
    }
    if bgr_for_overlay is not None:
        overlay = render_mask_overlay(bgr_for_overlay, masks)
        saved["overlay"] = save_image(Path(overlay_dir) / f"{stem}_mask_overlay.png", overlay)
    return saved
