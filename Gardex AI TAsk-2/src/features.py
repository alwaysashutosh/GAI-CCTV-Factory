"""Phase 7: Explainable geometric and masked colour feature extraction."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd

from src.detection import CandidateRegion
from src.preprocessing import PreprocessedImage


@dataclass(frozen=True)
class CandidateFeatures:
    """Numeric shape and masked colour features for a single candidate region."""

    image_name: str
    candidate_id: int
    source_mask: str
    area: float
    perimeter: float
    x: int
    y: int
    width: int
    height: int
    aspect_ratio: float
    circularity: float
    solidity: float
    extent: float
    mask_pixel_count: int
    circular_mean_h: float
    median_h: float
    mean_s: float
    median_s: float
    mean_v: float
    median_v: float
    red_hue_ratio: float
    orange_hue_ratio: float
    green_hue_ratio: float
    mean_l: float
    median_l: float
    mean_a: float
    median_a: float
    mean_b: float
    median_b: float

    def to_dict(self) -> dict[str, object]:
        """Return a flat dictionary suitable for CSV/DataFrame export."""
        return asdict(self)


def _safe_divide(numerator: float, denominator: float) -> float:
    """Divide safely, returning 0.0 when denominator is near zero or non-finite."""
    if denominator <= 1e-9 or not math.isfinite(numerator) or not math.isfinite(denominator):
        return 0.0
    return float(numerator / denominator)


def _circular_hue_mean_opencv(hue_values: np.ndarray) -> float:
    """Compute circular mean hue in OpenCV [0, 180) scale to handle red wrap-around at 0/179."""
    if hue_values.size == 0:
        return 0.0
    angles = hue_values.astype(np.float64) * (2.0 * math.pi / 180.0)
    sin_mean = float(np.mean(np.sin(angles)))
    cos_mean = float(np.mean(np.cos(angles)))
    if math.hypot(sin_mean, cos_mean) < 1e-9:
        return 0.0
    angle = math.atan2(sin_mean, cos_mean)
    if angle < 0.0:
        angle += 2.0 * math.pi
    return float(angle * (180.0 / (2.0 * math.pi)))


def _rasterize_candidate_patch(
    contour: np.ndarray,
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Rasterize a contour into a tight uint8 mask cropped to its clamped bounding box."""
    img_h, img_w = image_shape
    x, y, w, h = bbox
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + max(0, w))
    y2 = min(img_h, y + max(0, h))
    if x2 <= x1 or y2 <= y1 or contour is None or contour.size == 0:
        return np.zeros((0, 0), dtype=np.uint8), (0, 0, 0, 0)

    patch_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    shifted = contour.astype(np.int32).copy()
    shifted[:, :, 0] -= x1
    shifted[:, :, 1] -= y1
    cv2.drawContours(patch_mask, [shifted], -1, 255, thickness=cv2.FILLED)
    return patch_mask, (x1, y1, x2 - x1, y2 - y1)


def extract_candidate_features(
    candidate: CandidateRegion,
    preprocessed: PreprocessedImage,
    image_name: str = "",
) -> CandidateFeatures:
    """Extract geometric and region-masked HSV/LAB features for one candidate."""
    img_h, img_w = preprocessed.hsv.shape[:2]
    x, y, w, h = candidate.bbox

    aspect_ratio = _safe_divide(float(w), float(h))
    bbox_area = float(max(0, w) * max(0, h))

    contour = candidate.contour
    contour_area = float(cv2.contourArea(contour)) if contour is not None and contour.size > 0 else 0.0
    area = float(candidate.area) if candidate.area > 0.0 else contour_area
    perimeter = float(candidate.perimeter)
    circularity = (
        float(candidate.circularity)
        if candidate.circularity > 0.0
        else _safe_divide(4.0 * math.pi * area, perimeter * perimeter)
    )

    solidity = 0.0
    if contour is not None and len(contour) >= 3 and contour_area > 0.0:
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = min(1.0, max(0.0, _safe_divide(contour_area, hull_area)))

    extent = min(1.0, max(0.0, _safe_divide(area, bbox_area)))

    patch_mask, (px1, py1, pw, ph) = _rasterize_candidate_patch(
        contour, candidate.bbox, (img_h, img_w)
    )
    fg_indices = patch_mask > 0
    pixel_count = int(np.count_nonzero(fg_indices))

    if pixel_count == 0:
        return CandidateFeatures(
            image_name=image_name,
            candidate_id=candidate.candidate_id,
            source_mask=candidate.source_mask,
            area=round(area, 2),
            perimeter=round(perimeter, 2),
            x=x,
            y=y,
            width=w,
            height=h,
            aspect_ratio=round(aspect_ratio, 4),
            circularity=round(circularity, 4),
            solidity=round(solidity, 4),
            extent=round(extent, 4),
            mask_pixel_count=0,
            circular_mean_h=0.0,
            median_h=0.0,
            mean_s=0.0,
            median_s=0.0,
            mean_v=0.0,
            median_v=0.0,
            red_hue_ratio=0.0,
            orange_hue_ratio=0.0,
            green_hue_ratio=0.0,
            mean_l=0.0,
            median_l=0.0,
            mean_a=0.0,
            median_a=0.0,
            mean_b=0.0,
            median_b=0.0,
        )

    hsv_patch = preprocessed.hsv[py1 : py1 + ph, px1 : px1 + pw]
    hsv_pixels = hsv_patch[fg_indices]  # shape (N, 3)
    h_vals = hsv_pixels[:, 0]
    s_vals = hsv_pixels[:, 1]
    v_vals = hsv_pixels[:, 2]

    circular_mean_h = _circular_hue_mean_opencv(h_vals)
    median_h = float(np.median(h_vals))
    mean_s = float(np.mean(s_vals))
    median_s = float(np.median(s_vals))
    mean_v = float(np.mean(v_vals))
    median_v = float(np.median(v_vals))

    # Hue-band coverage ratios inside the candidate region (excluding very low-sat pixels).
    sat_ok = s_vals >= 50
    red_px = np.count_nonzero(sat_ok & ((h_vals <= 8) | (h_vals >= 168)))
    orange_px = np.count_nonzero(sat_ok & (h_vals >= 9) & (h_vals <= 26))
    green_px = np.count_nonzero(sat_ok & (h_vals >= 28) & (h_vals <= 65))
    red_hue_ratio = float(red_px / pixel_count)
    orange_hue_ratio = float(orange_px / pixel_count)
    green_hue_ratio = float(green_px / pixel_count)

    if preprocessed.lab is not None:
        lab_patch = preprocessed.lab[py1 : py1 + ph, px1 : px1 + pw]
        lab_pixels = lab_patch[fg_indices]
        mean_l = float(np.mean(lab_pixels[:, 0]))
        median_l = float(np.median(lab_pixels[:, 0]))
        mean_a = float(np.mean(lab_pixels[:, 1]))
        median_a = float(np.median(lab_pixels[:, 1]))
        mean_b = float(np.mean(lab_pixels[:, 2]))
        median_b = float(np.median(lab_pixels[:, 2]))
    else:
        mean_l = median_l = mean_a = median_a = mean_b = median_b = 0.0

    return CandidateFeatures(
        image_name=image_name,
        candidate_id=candidate.candidate_id,
        source_mask=candidate.source_mask,
        area=round(area, 2),
        perimeter=round(perimeter, 2),
        x=x,
        y=y,
        width=w,
        height=h,
        aspect_ratio=round(aspect_ratio, 4),
        circularity=round(circularity, 4),
        solidity=round(solidity, 4),
        extent=round(extent, 4),
        mask_pixel_count=pixel_count,
        circular_mean_h=round(circular_mean_h, 2),
        median_h=round(median_h, 2),
        mean_s=round(mean_s, 2),
        median_s=round(median_s, 2),
        mean_v=round(mean_v, 2),
        median_v=round(median_v, 2),
        red_hue_ratio=round(red_hue_ratio, 4),
        orange_hue_ratio=round(orange_hue_ratio, 4),
        green_hue_ratio=round(green_hue_ratio, 4),
        mean_l=round(mean_l, 2),
        median_l=round(median_l, 2),
        mean_a=round(mean_a, 2),
        median_a=round(median_a, 2),
        mean_b=round(mean_b, 2),
        median_b=round(median_b, 2),
    )


def extract_features_for_candidates(
    candidates: Sequence[CandidateRegion],
    preprocessed: PreprocessedImage,
    image_name: str = "",
) -> list[CandidateFeatures]:
    """Extract features for a sequence of candidate regions."""
    return [
        extract_candidate_features(cand, preprocessed, image_name=image_name)
        for cand in candidates
    ]


def export_features_csv(
    features: Sequence[CandidateFeatures],
    output_csv: str | Path,
) -> Path:
    """Write extracted candidate features to a CSV file."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([f.to_dict() for f in features])
    df.to_csv(out_path, index=False)
    return out_path
