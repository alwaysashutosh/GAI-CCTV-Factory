"""Phase 2: Classical image preprocessing (validation, resizing, smoothing, colour conversions)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import (
    GAUSSIAN_BLUR_KERNEL,
    GAUSSIAN_BLUR_SIGMA_X,
    MAX_IMAGE_SIDE,
    PREPROCESS_INTERMEDIATE_DIR,
)
from src.image_io import load_bgr_image, save_image


@dataclass(frozen=True)
class PreprocessedImage:
    """Container holding original and preprocessed representations of one image."""

    original_bgr: np.ndarray
    resized_bgr: np.ndarray
    blurred_bgr: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray | None
    scale_factor: float
    original_size: tuple[int, int]  # (width, height)
    processed_size: tuple[int, int]  # (width, height)


def validate_bgr_image(image: np.ndarray) -> None:
    """Validate that an image is a non-empty 3-channel uint8 BGR array."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or None.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}.")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image dtype, got {image.dtype}.")


def resize_preserving_aspect(
    image: np.ndarray,
    max_side: int | None = MAX_IMAGE_SIDE,
) -> tuple[np.ndarray, float]:
    """Downscale an image preserving aspect ratio if its longest side exceeds max_side."""
    validate_bgr_image(image)
    height, width = image.shape[:2]
    longest = max(height, width)
    if max_side is None or max_side <= 0 or longest <= max_side:
        return image.copy(), 1.0

    scale = max_side / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    # INTER_AREA avoids aliasing artifacts when downsampling high-resolution photos.
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, scale


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: tuple[int, int] = GAUSSIAN_BLUR_KERNEL,
    sigma_x: float = GAUSSIAN_BLUR_SIGMA_X,
) -> np.ndarray:
    """Apply modest Gaussian smoothing to suppress sensor noise while keeping edges sharp."""
    validate_bgr_image(image)
    kx, ky = kernel_size
    if kx <= 0 or ky <= 0 or kx % 2 == 0 or ky % 2 == 0:
        raise ValueError(f"Gaussian kernel dimensions must be positive odd integers, got {kernel_size}.")
    return cv2.GaussianBlur(image, (kx, ky), sigmaX=sigma_x)


def preprocess_image(
    image_or_path: np.ndarray | str | Path,
    max_side: int | None = MAX_IMAGE_SIDE,
    kernel_size: tuple[int, int] = GAUSSIAN_BLUR_KERNEL,
    sigma_x: float = GAUSSIAN_BLUR_SIGMA_X,
    include_lab: bool = True,
) -> PreprocessedImage:
    """Load/validate BGR input, resize if large, blur modestly, and convert to HSV/LAB."""
    if isinstance(image_or_path, (str, Path)):
        original_bgr = load_bgr_image(image_or_path)
    else:
        validate_bgr_image(image_or_path)
        original_bgr = image_or_path.copy()

    orig_h, orig_w = original_bgr.shape[:2]
    resized_bgr, scale = resize_preserving_aspect(original_bgr, max_side=max_side)
    proc_h, proc_w = resized_bgr.shape[:2]

    blurred_bgr = apply_gaussian_blur(resized_bgr, kernel_size=kernel_size, sigma_x=sigma_x)
    hsv = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB) if include_lab else None

    return PreprocessedImage(
        original_bgr=original_bgr,
        resized_bgr=resized_bgr,
        blurred_bgr=blurred_bgr,
        hsv=hsv,
        lab=lab,
        scale_factor=scale,
        original_size=(orig_w, orig_h),
        processed_size=(proc_w, proc_h),
    )


def _render_hsv_visualization(hsv: np.ndarray) -> np.ndarray:
    """Render an interpretable BGR montage of HSV channels (Hue colorized, S, V)."""
    h_chan, s_chan, v_chan = cv2.split(hsv)
    # Visualize Hue at full saturation/value so red, orange, yellow, and green are intuitive.
    pure_hue_hsv = np.stack(
        [h_chan, np.full_like(h_chan, 255), np.full_like(v_chan, 255)],
        axis=-1,
    )
    hue_bgr = cv2.cvtColor(pure_hue_hsv, cv2.COLOR_HSV2BGR)
    sat_bgr = cv2.cvtColor(s_chan, cv2.COLOR_GRAY2BGR)
    val_bgr = cv2.cvtColor(v_chan, cv2.COLOR_GRAY2BGR)

    for panel, label in ((hue_bgr, "H (Hue)"), (sat_bgr, "S (Sat)"), (val_bgr, "V (Val)")):
        cv2.putText(
            panel,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255) if label != "H (Hue)" else (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return cv2.hconcat([hue_bgr, sat_bgr, val_bgr])


def _render_lab_visualization(lab: np.ndarray) -> np.ndarray:
    """Render an interpretable BGR montage of LAB channels (L, a* green-red, b* blue-yellow)."""
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_bgr = cv2.cvtColor(l_chan, cv2.COLOR_GRAY2BGR)
    # Map a* (green->red) and b* (blue->yellow) with high-contrast OpenCV colormaps.
    a_bgr = cv2.applyColorMap(a_chan, cv2.COLORMAP_JET)
    b_bgr = cv2.applyColorMap(b_chan, cv2.COLORMAP_VIRIDIS)

    for panel, label in ((l_bgr, "L* (Light)"), (a_bgr, "a* (Grn-Red)"), (b_bgr, "b* (Blu-Yel)")):
        cv2.putText(
            panel,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return cv2.hconcat([l_bgr, a_bgr, b_bgr])


def save_preprocessing_visualizations(
    result: PreprocessedImage,
    stem: str,
    output_dir: str | Path = PREPROCESS_INTERMEDIATE_DIR,
) -> dict[str, Path]:
    """Save original, blurred, HSV visualization, LAB visualization, and combined overview."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    saved["original"] = save_image(out_root / f"{stem}_01_original.png", result.original_bgr)
    saved["blurred"] = save_image(out_root / f"{stem}_02_blurred.png", result.blurred_bgr)

    hsv_vis = _render_hsv_visualization(result.hsv)
    saved["hsv_vis"] = save_image(out_root / f"{stem}_03_hsv_vis.png", hsv_vis)

    if result.lab is not None:
        lab_vis = _render_lab_visualization(result.lab)
        saved["lab_vis"] = save_image(out_root / f"{stem}_04_lab_vis.png", lab_vis)

    return saved
