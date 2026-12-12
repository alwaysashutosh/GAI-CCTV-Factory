"""Unit tests for Phase 5 contour and connected-component candidate detection."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from src.detection import (
    candidates_to_records,
    extract_candidate_regions,
    extract_contours_from_mask,
)
from src.segmentation import CleanedSegmentationMasks
from src.visualization import draw_contour_candidates


def test_extract_contours_filters_tiny_noise_and_computes_circularity() -> None:
    mask = np.zeros((300, 400), dtype=np.uint8)
    # Valid circle radius 40 -> area ~ 5026, circularity ~ 0.89-1.0
    cv2.circle(mask, (120, 150), 40, 255, -1)
    # Valid rectangle 70x40 -> area 2800
    cv2.rectangle(mask, (250, 110), (320, 150), 255, -1)
    # Tiny noise square 8x8 -> area 64 (must be filtered out)
    cv2.rectangle(mask, (20, 20), (28, 28), 255, -1)

    candidates, raw_count = extract_contours_from_mask(
        mask, source_mask="orange_mask", min_area=300.0, max_area=100000.0
    )
    assert raw_count == 3
    assert len(candidates) == 2

    # Sorted top-to-bottom by bbox y: rect at y=110 comes first, circle at y=110 (x=80) comes before x=250
    circle_cand, rect_cand = candidates[0], candidates[1]
    assert math.isclose(circle_cand.centroid[0], 120.0, abs_tol=1.5)
    assert math.isclose(circle_cand.centroid[1], 150.0, abs_tol=1.5)
    assert 0.85 <= circle_cand.circularity <= 1.05
    assert rect_cand.bbox == (250, 110, 71, 41)
    assert rect_cand.circularity < circle_cand.circularity


def test_extract_candidate_regions_and_debug_draw(tmp_path: Path) -> None:
    apple_mask = np.zeros((240, 360), dtype=np.uint8)
    orange_mask = np.zeros((240, 360), dtype=np.uint8)
    cv2.circle(apple_mask, (90, 120), 38, 255, -1)
    cv2.circle(orange_mask, (260, 120), 38, 255, -1)
    orange_mask[10:15, 10:15] = 255  # tiny noise

    cleaned = CleanedSegmentationMasks(
        apple_mask=apple_mask,
        orange_mask=orange_mask,
        combined_mask=cv2.bitwise_or(apple_mask, orange_mask),
        overlap_mask=np.zeros_like(apple_mask),
        open_kernel_size=5,
        close_kernel_size=9,
    )
    candidates, stats = extract_candidate_regions(cleaned, min_area=300.0)
    assert stats["raw_apple_contours"] == 1
    assert stats["accepted_apple_candidates"] == 1
    assert stats["raw_orange_contours"] == 2
    assert stats["accepted_orange_candidates"] == 1
    assert [c.candidate_id for c in candidates] == [1, 2]

    records = candidates_to_records(candidates, image_name="unit.png")
    assert len(records) == 2
    assert set(records[0].keys()) == {
        "image_name",
        "candidate_id",
        "source_mask",
        "area",
        "perimeter",
        "x",
        "y",
        "width",
        "height",
        "centroid_x",
        "centroid_y",
        "circularity",
    }

    canvas = np.full((240, 360, 3), 255, dtype=np.uint8)
    out_file = tmp_path / "contours.png"
    drawn = draw_contour_candidates(canvas, candidates, output_path=out_file)
    assert out_file.exists()
    assert drawn.shape == canvas.shape
