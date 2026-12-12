"""Unit tests for Phase 7 candidate feature extraction."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.detection import CandidateRegion
from src.features import (
    export_features_csv,
    extract_candidate_features,
    extract_features_for_candidates,
)
from src.preprocessing import preprocess_image


def test_geometry_and_masked_colour_exclude_background() -> None:
    # Draw an orange circle on a pure blue background inside a square bbox.
    # If background leaked into bbox stats, circular_mean_h would shift toward ~120 (blue).
    hsv = np.zeros((200, 200, 3), dtype=np.uint8)
    hsv[:, :] = (120, 255, 255)  # vivid blue background
    cv2.circle(hsv, (100, 100), 45, (16, 230, 230), -1)  # orange disc
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    prep = preprocess_image(bgr, max_side=None, kernel_size=(3, 3))

    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 45, 255, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = contours[0]
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    bbox = cv2.boundingRect(cnt)
    cand = CandidateRegion(
        candidate_id=1,
        source_mask="orange_mask",
        contour=cnt,
        area=area,
        perimeter=perim,
        bbox=bbox,
        centroid=(100.0, 100.0),
        circularity=(4.0 * math.pi * area) / (perim * perim),
    )

    feat = extract_candidate_features(cand, prep, image_name="orange_on_blue.png")
    assert 0.85 <= feat.circularity <= 1.0
    assert feat.solidity >= 0.95
    assert 0.70 <= feat.extent <= 0.85  # circle inside square ~ pi/4 = 0.785
    assert 0.95 <= feat.aspect_ratio <= 1.05
    assert 12.0 <= feat.circular_mean_h <= 20.0
    assert feat.orange_hue_ratio >= 0.90
    assert feat.red_hue_ratio <= 0.05
    assert feat.mean_a > 128.0 and feat.mean_b > 128.0


def test_red_wraparound_circular_hue_mean() -> None:
    # Half pixels at H=2, half at H=176 -> circular mean should be near 179/0, NOT ~89.
    hsv = np.zeros((160, 160, 3), dtype=np.uint8)
    hsv[:, :, 2] = 255
    cv2.circle(hsv, (80, 80), 40, (2, 220, 200), -1)
    hsv[:80, :][cv2.circle(np.zeros((160, 160), dtype=np.uint8), (80, 80), 40, 255, -1)[:80, :] > 0] = (
        176,
        220,
        200,
    )
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    prep = preprocess_image(bgr, max_side=None, kernel_size=(3, 3))

    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(mask, (80, 80), 40, 255, -1)
    cnt = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    cand = CandidateRegion(
        candidate_id=1,
        source_mask="apple_mask",
        contour=cnt,
        area=float(cv2.contourArea(cnt)),
        perimeter=float(cv2.arcLength(cnt, True)),
        bbox=cv2.boundingRect(cnt),
        centroid=(80.0, 80.0),
        circularity=0.9,
    )

    feat = extract_candidate_features(cand, prep)
    assert feat.circular_mean_h >= 170.0 or feat.circular_mean_h <= 8.0
    assert feat.red_hue_ratio >= 0.85


def test_concave_l_shape_solidity_and_degenerate_empty_region_safe(tmp_path: Path) -> None:
    bgr = np.full((120, 120, 3), 255, dtype=np.uint8)
    prep = preprocess_image(bgr, max_side=None, kernel_size=(3, 3))

    # L-shaped polygon has solidity noticeably < 1.0
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (45, 90), 255, -1)
    cv2.rectangle(mask, (20, 65), (90, 90), 255, -1)
    cnt = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    l_cand = CandidateRegion(
        candidate_id=1,
        source_mask="apple_mask",
        contour=cnt,
        area=float(cv2.contourArea(cnt)),
        perimeter=float(cv2.arcLength(cnt, True)),
        bbox=cv2.boundingRect(cnt),
        centroid=(45.0, 65.0),
        circularity=0.4,
    )

    empty_cand = CandidateRegion(
        candidate_id=2,
        source_mask="orange_mask",
        contour=np.zeros((0, 1, 2), dtype=np.int32),
        area=0.0,
        perimeter=0.0,
        bbox=(0, 0, 0, 0),
        centroid=(0.0, 0.0),
        circularity=0.0,
    )

    feats = extract_features_for_candidates([l_cand, empty_cand], prep, image_name="edge.png")
    assert feats[0].solidity < 0.80
    assert feats[1].mask_pixel_count == 0
    assert feats[1].aspect_ratio == 0.0
    assert feats[1].circularity == 0.0
    assert not any(math.isnan(v) for v in feats[1].to_dict().values() if isinstance(v, float))

    csv_path = export_features_csv(feats, tmp_path / "features.csv")
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 2
