"""Unit and end-to-end tests for Phase 9 full fruit detection pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.classification import ClassificationResult
from src.detection import (
    detect_fruits_in_image,
    reconcile_and_filter_detections,
    run_detection_pipeline,
)
from src.features import CandidateFeatures
from src.image_io import save_image


def _draw_synthetic_fruit(
    hsv: np.ndarray,
    center: tuple[int, int],
    radius: int,
    hue: int,
    sat: int = 215,
    val: int = 220,
) -> None:
    cv2.circle(hsv, center, radius, (hue, sat, val), -1)
    # Subtle darker rim aids watershed separation when touching
    cv2.circle(hsv, center, radius, (hue, sat, max(90, val - 55)), 2)


def test_plain_background_returns_zero_detections() -> None:
    plain = np.full((240, 320, 3), 245, dtype=np.uint8)
    result = detect_fruits_in_image(plain, image_name="plain.png")
    assert result.apple_count == 0
    assert result.orange_count == 0
    assert result.total_fruit_count == 0
    assert result.detections == []


def test_isolated_apple_and_orange_and_multiple_separated_fruits() -> None:
    hsv = np.zeros((320, 480, 3), dtype=np.uint8)
    hsv[:, :, 2] = 248  # clean white background
    _draw_synthetic_fruit(hsv, (110, 100), 42, hue=176, sat=210, val=195)  # red apple 1
    _draw_synthetic_fruit(hsv, (350, 100), 42, hue=18, sat=225, val=230)   # orange 1
    _draw_synthetic_fruit(hsv, (110, 230), 42, hue=2, sat=210, val=195)    # red apple 2
    _draw_synthetic_fruit(hsv, (350, 230), 42, hue=17, sat=225, val=230)   # orange 2

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    res = detect_fruits_in_image(bgr, image_name="separated.png")
    assert res.apple_count == 2
    assert res.orange_count == 2
    assert res.total_fruit_count == 4
    labels = [d.label for d in res.detections]
    assert labels == ["Apple 1", "Orange 1", "Apple 2", "Orange 2"]


def test_touching_fruits_separated_and_counted() -> None:
    hsv = np.zeros((280, 420, 3), dtype=np.uint8)
    hsv[:, :, 2] = 248
    # Two touching oranges (centers 84px apart, radius 45 -> 6px overlap)
    _draw_synthetic_fruit(hsv, (110, 140), 45, hue=18, sat=225, val=230)
    _draw_synthetic_fruit(hsv, (194, 140), 45, hue=18, sat=225, val=230)
    # Isolated red apple
    _draw_synthetic_fruit(hsv, (330, 140), 45, hue=176, sat=210, val=195)

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    res = detect_fruits_in_image(bgr, image_name="touching.png")
    assert res.orange_count == 2
    assert res.apple_count == 1
    assert res.total_fruit_count == 3


def test_duplicate_reconciliation_prevents_double_counting() -> None:
    feat_main = CandidateFeatures(
        image_name="dup.png",
        candidate_id=1,
        source_mask="apple_mask",
        area=15000.0,
        perimeter=460.0,
        x=50,
        y=50,
        width=140,
        height=140,
        aspect_ratio=1.0,
        circularity=0.89,
        solidity=0.95,
        extent=0.77,
        mask_pixel_count=15000,
        circular_mean_h=178.0,
        median_h=178.0,
        mean_s=190.0,
        median_s=195.0,
        mean_v=170.0,
        median_v=170.0,
        red_hue_ratio=0.95,
        orange_hue_ratio=0.03,
        green_hue_ratio=0.0,
        mean_l=110.0,
        median_l=110.0,
        mean_a=175.0,
        median_a=175.0,
        mean_b=155.0,
        median_b=155.0,
    )
    # Overlapping secondary orange_mask detection inside the same apple footprint
    feat_dup = CandidateFeatures(
        image_name="dup.png",
        candidate_id=2,
        source_mask="orange_mask",
        area=4500.0,
        perimeter=280.0,
        x=75,
        y=75,
        width=80,
        height=80,
        aspect_ratio=1.0,
        circularity=0.72,
        solidity=0.88,
        extent=0.70,
        mask_pixel_count=4500,
        circular_mean_h=17.0,
        median_h=17.0,
        mean_s=195.0,
        median_s=195.0,
        mean_v=215.0,
        median_v=215.0,
        red_hue_ratio=0.02,
        orange_hue_ratio=0.96,
        green_hue_ratio=0.0,
        mean_l=175.0,
        median_l=175.0,
        mean_a=145.0,
        median_a=145.0,
        mean_b=185.0,
        median_b=185.0,
    )
    cls_main = ClassificationResult("dup.png", 1, "apple_mask", "apple", 0.94, 0.94, 0.1, 0.84, "apple")
    cls_dup = ClassificationResult("dup.png", 2, "orange_mask", "orange", 0.90, 0.1, 0.90, 0.80, "orange")

    kept, unknown = reconcile_and_filter_detections(
        [feat_main, feat_dup],
        [cls_main, cls_dup],
        processed_shape=(400, 400),
        original_size=(400, 400),
        scale_factor=1.0,
        image_name="dup.png",
    )
    assert len(kept) == 1
    assert kept[0].label == "Apple 1"
    assert unknown == []


def test_run_detection_pipeline_single_and_directory_reports(tmp_path: Path) -> None:
    in_dir = tmp_path / "imgs"
    out_dir = tmp_path / "annotated"
    rep_dir = tmp_path / "reports"

    hsv = np.zeros((260, 320, 3), dtype=np.uint8)
    hsv[:, :, 2] = 248
    _draw_synthetic_fruit(hsv, (90, 130), 40, hue=176, sat=210, val=195)
    _draw_synthetic_fruit(hsv, (230, 130), 40, hue=18, sat=225, val=230)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    img_path = in_dir / "sample.png"
    save_image(img_path, bgr)

    summary_df, det_df = run_detection_pipeline(
        input_path=in_dir,
        output_dir=out_dir,
        reports_dir=rep_dir,
    )
    assert len(summary_df) == 1
    assert int(summary_df.loc[0, "apple_count"]) == 1
    assert int(summary_df.loc[0, "orange_count"]) == 1
    assert int(summary_df.loc[0, "total_fruit_count"]) == 2
    assert len(det_df) == 2

    annotated_out = out_dir / "sample_detected.png"
    assert annotated_out.exists()
    assert (rep_dir / "detections.csv").exists()
    assert (rep_dir / "detections.json").exists()
    assert (rep_dir / "detection_summary.csv").exists()
    assert (rep_dir / "detection_summary.json").exists()
    assert (rep_dir / "detection_features.csv").exists()

    parsed = json.loads((rep_dir / "detections.json").read_text(encoding="utf-8"))
    assert len(parsed) == 2
    assert {p["predicted_class"] for p in parsed} == {"apple", "orange"}
    df_read = pd.read_csv(rep_dir / "detections.csv")
    assert len(df_read) == 2
