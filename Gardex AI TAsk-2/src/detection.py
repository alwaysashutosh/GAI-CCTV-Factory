"""Phase 5+: Candidate region extraction and detection orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.config import (
    MAX_CONTOUR_AREA_RATIO,
    MIN_CONTOUR_AREA_PX,
    MIN_CONTOUR_AREA_RATIO,
)
from src.segmentation import CleanedSegmentationMasks


@dataclass(frozen=True)
class CandidateRegion:
    """Structured representation of a single candidate fruit contour region."""

    candidate_id: int
    source_mask: str
    contour: np.ndarray
    area: float
    perimeter: float
    bbox: tuple[int, int, int, int]  # (x, y, width, height)
    centroid: tuple[float, float]  # (cx, cy)
    circularity: float

    def to_record(self, image_name: str = "") -> dict[str, object]:
        """Return a flat serializable dictionary without the raw contour array."""
        x, y, w, h = self.bbox
        return {
            "image_name": image_name,
            "candidate_id": self.candidate_id,
            "source_mask": self.source_mask,
            "area": round(self.area, 2),
            "perimeter": round(self.perimeter, 2),
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "centroid_x": round(self.centroid[0], 2),
            "centroid_y": round(self.centroid[1], 2),
            "circularity": round(self.circularity, 4),
        }


def compute_area_bounds(
    image_shape: tuple[int, ...],
    min_area_px: int = MIN_CONTOUR_AREA_PX,
    min_area_ratio: float = MIN_CONTOUR_AREA_RATIO,
    max_area_ratio: float = MAX_CONTOUR_AREA_RATIO,
) -> tuple[float, float]:
    """Compute (min_area, max_area) in pixels for filtering noise and full-frame blobs."""
    if len(image_shape) < 2:
        raise ValueError(f"Expected at least 2D shape, got {image_shape}.")
    total_area = float(int(image_shape[0]) * int(image_shape[1]))
    min_area = max(float(min_area_px), total_area * float(min_area_ratio))
    max_area = total_area * float(max_area_ratio)
    return min_area, max_area


def _compute_centroid(contour: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    """Compute contour centroid via spatial moments with bbox-center fallback."""
    moments = cv2.moments(contour)
    if moments["m00"] > 1e-6:
        return (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))
    x, y, w, h = bbox
    return (float(x + w / 2.0), float(y + h / 2.0))


def _compute_circularity(area: float, perimeter: float) -> float:
    """Compute isoperimetric quotient 4*pi*area/perimeter^2, safely guarded."""
    if perimeter <= 1e-6 or area <= 0.0:
        return 0.0
    return float((4.0 * math.pi * area) / (perimeter * perimeter))


def extract_contours_from_mask(
    mask: np.ndarray,
    source_mask: str,
    min_area: float | None = None,
    max_area: float | None = None,
    start_id: int = 1,
) -> tuple[list[CandidateRegion], int]:
    """Find external contours from a binary mask and filter tiny noise regions.

    Returns (accepted_candidates, raw_external_contour_count).
    """
    if mask is None or mask.size == 0 or mask.ndim != 2:
        raise ValueError("Expected a non-empty 2D binary mask.")

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    auto_min, auto_max = compute_area_bounds(binary.shape)
    eff_min = auto_min if min_area is None else float(min_area)
    eff_max = auto_max if max_area is None else float(max_area)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Sort deterministically top-to-bottom, left-to-right by bounding box.
    contours_with_bbox = [(c, cv2.boundingRect(c)) for c in contours]
    contours_with_bbox.sort(key=lambda item: (item[1][1], item[1][0]))

    candidates: list[CandidateRegion] = []
    next_id = start_id
    for contour, bbox in contours_with_bbox:
        area = float(cv2.contourArea(contour))
        if area < eff_min or area > eff_max:
            continue
        perimeter = float(cv2.arcLength(contour, closed=True))
        centroid = _compute_centroid(contour, bbox)
        circularity = _compute_circularity(area, perimeter)
        candidates.append(
            CandidateRegion(
                candidate_id=next_id,
                source_mask=source_mask,
                contour=contour,
                area=area,
                perimeter=perimeter,
                bbox=bbox,
                centroid=centroid,
                circularity=circularity,
            )
        )
        next_id += 1

    return candidates, len(contours)


def extract_candidate_regions(
    cleaned_masks: CleanedSegmentationMasks,
    min_area: float | None = None,
    max_area: float | None = None,
) -> tuple[list[CandidateRegion], dict[str, int]]:
    """Extract candidate regions separately from cleaned apple and orange masks."""
    apple_cands, raw_apple = extract_contours_from_mask(
        cleaned_masks.apple_mask,
        source_mask="apple_mask",
        min_area=min_area,
        max_area=max_area,
        start_id=1,
    )
    orange_cands, raw_orange = extract_contours_from_mask(
        cleaned_masks.orange_mask,
        source_mask="orange_mask",
        min_area=min_area,
        max_area=max_area,
        start_id=len(apple_cands) + 1,
    )
    stats = {
        "raw_apple_contours": raw_apple,
        "accepted_apple_candidates": len(apple_cands),
        "raw_orange_contours": raw_orange,
        "accepted_orange_candidates": len(orange_cands),
    }
    return apple_cands + orange_cands, stats


def candidates_to_records(
    candidates: Sequence[CandidateRegion],
    image_name: str = "",
) -> list[dict[str, object]]:
    """Convert candidate regions into a list of flat dictionaries for CSV/DataFrame export."""
    return [c.to_record(image_name=image_name) for c in candidates]
