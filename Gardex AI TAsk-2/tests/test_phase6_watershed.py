"""Unit tests for Phase 6 distance transform and watershed separation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.watershed import run_watershed_on_mask, save_watershed_debug_visualizations


def test_watershed_handles_empty_mask_gracefully() -> None:
    bgr = np.full((160, 200, 3), 255, dtype=np.uint8)
    empty_mask = np.zeros((160, 200), dtype=np.uint8)
    res = run_watershed_on_mask(bgr, empty_mask, source_mask="orange_mask")
    assert res.candidates == []
    assert res.raw_region_count == 0


def test_watershed_keeps_separated_fruits_as_single_regions() -> None:
    bgr = np.full((240, 360, 3), 255, dtype=np.uint8)
    mask = np.zeros((240, 360), dtype=np.uint8)
    for cx in (90, 260):
        cv2.circle(bgr, (cx, 120), 42, (0, 140, 255), -1)
        cv2.circle(mask, (cx, 120), 42, 255, -1)

    res = run_watershed_on_mask(bgr, mask, source_mask="orange_mask", min_area=400.0)
    assert len(res.candidates) == 2
    assert all(c.area > 4500.0 for c in res.candidates)


def test_watershed_separates_two_touching_fruits_into_two_candidates(tmp_path: Path) -> None:
    bgr = np.full((240, 360, 3), 255, dtype=np.uint8)
    mask = np.zeros((240, 360), dtype=np.uint8)
    # Draw two overlapping/touching orange discs with distinct shaded edges
    cv2.circle(bgr, (130, 120), 50, (0, 140, 255), -1)
    cv2.circle(bgr, (130, 120), 50, (0, 90, 200), 3)
    cv2.circle(bgr, (218, 120), 50, (0, 140, 255), -1)
    cv2.circle(bgr, (218, 120), 50, (0, 90, 200), 3)

    cv2.circle(mask, (130, 120), 50, 255, -1)
    cv2.circle(mask, (218, 120), 50, 255, -1)

    # Confirm raw mask is 1 connected component before watershed
    num_cc, _ = cv2.connectedComponents((mask > 0).astype(np.uint8))
    assert num_cc - 1 == 1

    res = run_watershed_on_mask(bgr, mask, source_mask="orange_mask", min_area=400.0)
    assert len(res.candidates) == 2

    # Ensure boundary pixels (-1) are excluded from candidate areas
    total_cand_area = sum(c.area for c in res.candidates)
    assert total_cand_area < float((mask > 0).sum())

    saved = save_watershed_debug_visualizations(bgr, res, stem="touching", output_dir=tmp_path)
    assert set(saved.keys()) == {"markers", "boundaries", "regions", "summary"}
    for p in saved.values():
        assert p.exists()
