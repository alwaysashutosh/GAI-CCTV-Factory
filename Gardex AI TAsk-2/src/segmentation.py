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
    MORPH_CLOSE_ITERATIONS,
    MORPH_CLOSE_MAX_KERNEL,
    MORPH_CLOSE_MIN_KERNEL,
    MORPH_CLOSE_MIN_SIDE_RATIO,
    MORPH_KERNEL_SHAPE,
    MORPH_OPEN_ITERATIONS,
    MORPH_OPEN_MAX_KERNEL,
    MORPH_OPEN_MIN_KERNEL,
    MORPH_OPEN_MIN_SIDE_RATIO,
    MORPHOLOGY_INTERMEDIATE_DIR,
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


@dataclass(frozen=True)
class CleanedSegmentationMasks:
    """Morphologically cleaned class masks plus kernel sizes used."""

    apple_mask: np.ndarray
    orange_mask: np.ndarray
    combined_mask: np.ndarray
    overlap_mask: np.ndarray
    open_kernel_size: int
    close_kernel_size: int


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


def compute_relative_kernel_size(
    image_shape: tuple[int, ...],
    ratio: float,
    min_size: int = 3,
    max_size: int = 15,
) -> int:
    """Compute an odd kernel size proportional to min(height, width), clamped to [min_size, max_size]."""
    if len(image_shape) < 2:
        raise ValueError(f"Expected at least 2D shape, got {image_shape}.")
    min_dim = min(int(image_shape[0]), int(image_shape[1]))
    raw = int(round(min_dim * ratio))
    clamped = max(min_size, min(max_size, raw))
    if clamped % 2 == 0:
        clamped = clamped + 1 if clamped + 1 <= max_size else max(min_size, clamped - 1)
    return clamped


def _make_structuring_element(kernel_size: int, kernel_shape: str = MORPH_KERNEL_SHAPE) -> np.ndarray:
    """Create a symmetric odd-sized OpenCV structuring element."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"Morphology kernel size must be a positive odd integer, got {kernel_size}.")
    shape_map = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
    }
    if kernel_shape not in shape_map:
        raise ValueError(f"Unsupported kernel shape '{kernel_shape}'. Choose from {list(shape_map)}.")
    return cv2.getStructuringElement(shape_map[kernel_shape], (kernel_size, kernel_size))


def clean_binary_mask(
    mask: np.ndarray,
    open_kernel_size: int | None = None,
    close_kernel_size: int | None = None,
    open_iterations: int = MORPH_OPEN_ITERATIONS,
    close_iterations: int = MORPH_CLOSE_ITERATIONS,
    kernel_shape: str = MORPH_KERNEL_SHAPE,
) -> np.ndarray:
    """Remove small isolated specks (opening) then fill small interior gaps (closing)."""
    if mask is None or mask.size == 0 or mask.ndim != 2:
        raise ValueError("Expected a non-empty 2D binary mask.")

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    k_open = (
        open_kernel_size
        if open_kernel_size is not None
        else compute_relative_kernel_size(
            binary.shape,
            ratio=MORPH_OPEN_MIN_SIDE_RATIO,
            min_size=MORPH_OPEN_MIN_KERNEL,
            max_size=MORPH_OPEN_MAX_KERNEL,
        )
    )
    k_close = (
        close_kernel_size
        if close_kernel_size is not None
        else compute_relative_kernel_size(
            binary.shape,
            ratio=MORPH_CLOSE_MIN_SIDE_RATIO,
            min_size=MORPH_CLOSE_MIN_KERNEL,
            max_size=MORPH_CLOSE_MAX_KERNEL,
        )
    )

    cleaned = binary
    if open_iterations > 0:
        open_elem = _make_structuring_element(k_open, kernel_shape=kernel_shape)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_elem, iterations=open_iterations)
    if close_iterations > 0:
        close_elem = _make_structuring_element(k_close, kernel_shape=kernel_shape)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_elem, iterations=close_iterations)
    return cleaned


def clean_segmentation_masks(
    masks: SegmentationMasks,
    open_kernel_size: int | None = None,
    close_kernel_size: int | None = None,
    open_iterations: int = MORPH_OPEN_ITERATIONS,
    close_iterations: int = MORPH_CLOSE_ITERATIONS,
    kernel_shape: str = MORPH_KERNEL_SHAPE,
) -> CleanedSegmentationMasks:
    """Clean apple and orange masks separately first, then combine them."""
    k_open = (
        open_kernel_size
        if open_kernel_size is not None
        else compute_relative_kernel_size(
            masks.apple_mask.shape,
            ratio=MORPH_OPEN_MIN_SIDE_RATIO,
            min_size=MORPH_OPEN_MIN_KERNEL,
            max_size=MORPH_OPEN_MAX_KERNEL,
        )
    )
    k_close = (
        close_kernel_size
        if close_kernel_size is not None
        else compute_relative_kernel_size(
            masks.apple_mask.shape,
            ratio=MORPH_CLOSE_MIN_SIDE_RATIO,
            min_size=MORPH_CLOSE_MIN_KERNEL,
            max_size=MORPH_CLOSE_MAX_KERNEL,
        )
    )

    clean_apple = clean_binary_mask(
        masks.apple_mask,
        open_kernel_size=k_open,
        close_kernel_size=k_close,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        kernel_shape=kernel_shape,
    )
    clean_orange = clean_binary_mask(
        masks.orange_mask,
        open_kernel_size=k_open,
        close_kernel_size=k_close,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        kernel_shape=kernel_shape,
    )
    clean_combined = cv2.bitwise_or(clean_apple, clean_orange)
    clean_overlap = cv2.bitwise_and(clean_apple, clean_orange)
    return CleanedSegmentationMasks(
        apple_mask=clean_apple,
        orange_mask=clean_orange,
        combined_mask=clean_combined,
        overlap_mask=clean_overlap,
        open_kernel_size=k_open,
        close_kernel_size=k_close,
    )


def count_mask_components(mask: np.ndarray, tiny_area_threshold: int = 100) -> tuple[int, int]:
    """Return (total_foreground_components, tiny_components_count) for mask diagnostics."""
    binary = np.where(mask > 0, 1, 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([], dtype=np.int32)
    tiny = int((areas < tiny_area_threshold).sum()) if areas.size > 0 else 0
    return int(max(0, num_labels - 1)), tiny


def save_morphology_comparison(
    raw_masks: SegmentationMasks,
    cleaned: CleanedSegmentationMasks,
    stem: str,
    masks_dir: str | Path = MASKS_DIR,
    output_dir: str | Path = MORPHOLOGY_INTERMEDIATE_DIR,
) -> dict[str, Path]:
    """Save cleaned masks and a before-and-after comparison image for apple, orange, and combined."""
    out_masks = Path(masks_dir)
    saved: dict[str, Path] = {
        "cleaned_apple_mask": save_image(out_masks / f"cleaned_apple_mask_{stem}.png", cleaned.apple_mask),
        "cleaned_orange_mask": save_image(out_masks / f"cleaned_orange_mask_{stem}.png", cleaned.orange_mask),
        "cleaned_combined_mask": save_image(
            out_masks / f"cleaned_combined_mask_{stem}.png", cleaned.combined_mask
        ),
    }

    rows: list[np.ndarray] = []
    for title, raw, clean in (
        ("Apple", raw_masks.apple_mask, cleaned.apple_mask),
        ("Orange", raw_masks.orange_mask, cleaned.orange_mask),
        ("Combined", raw_masks.combined_mask, cleaned.combined_mask),
    ):
        raw_cc, raw_tiny = count_mask_components(raw)
        clean_cc, clean_tiny = count_mask_components(clean)
        left = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        right = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        cv2.putText(
            left,
            f"Raw {title} (CC={raw_cc}, tiny={raw_tiny})",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            right,
            f"Clean {title} open={cleaned.open_kernel_size} close={cleaned.close_kernel_size} (CC={clean_cc}, tiny={clean_tiny})",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        rows.append(cv2.hconcat([left, right]))

    comparison = cv2.vconcat(rows)
    saved["comparison"] = save_image(Path(output_dir) / f"{stem}_before_after.png", comparison)
    return saved
