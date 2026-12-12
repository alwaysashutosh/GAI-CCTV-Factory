"""Unit tests for Phase 10 evaluation metrics and end-to-end dataset evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.detection import detect_fruits_in_image
from src.evaluation import compute_count_accuracy_pct, evaluate_mixed_dataset
from src.image_io import save_image


def test_compute_count_accuracy_pct_edge_cases() -> None:
    assert compute_count_accuracy_pct(5, 5) == 100.0
    assert compute_count_accuracy_pct(0, 0) == 100.0
    assert compute_count_accuracy_pct(2, 0) == 0.0
    assert compute_count_accuracy_pct(4, 5) == 80.0
    assert compute_count_accuracy_pct(15, 5) == 0.0


def test_isolated_apple_and_orange_single_pair() -> None:
    hsv = np.zeros((240, 340, 3), dtype=np.uint8)
    hsv[:, :, 2] = 248
    cv2.circle(hsv, (90, 120), 42, (176, 210, 195), -1)   # one isolated red apple
    cv2.circle(hsv, (250, 120), 42, (18, 225, 230), -1)   # one isolated orange
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    res = detect_fruits_in_image(bgr, image_name="pair.png")
    assert res.apple_count == 1
    assert res.orange_count == 1
    assert res.total_fruit_count == 2
    assert [d.label for d in res.detections] == ["Apple 1", "Orange 1"]


def test_evaluate_mixed_dataset_writes_csv_and_json(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "input").mkdir(parents=True)

    hsv = np.zeros((240, 340, 3), dtype=np.uint8)
    hsv[:, :, 2] = 248
    cv2.circle(hsv, (90, 120), 42, (176, 210, 195), -1)
    cv2.circle(hsv, (250, 120), 42, (18, 225, 230), -1)
    save_image(dataset_dir / "input" / "pair.png", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

    gt_csv = tmp_path / "gt.csv"
    pd.DataFrame(
        [
            {
                "filename": "pair.png",
                "split": "input",
                "apple_count": 1,
                "orange_count": 1,
                "total_count": 2,
                "notes": "Synthetic pair",
            }
        ]
    ).to_csv(gt_csv, index=False)

    out_csv = tmp_path / "eval.csv"
    out_json = tmp_path / "eval.json"
    eval_df, summary = evaluate_mixed_dataset(
        dataset_dir=dataset_dir,
        ground_truth_csv=gt_csv,
        output_csv=out_csv,
        output_json=out_json,
    )
    assert out_csv.exists()
    assert out_json.exists()
    assert len(eval_df) == 1
    assert summary["overall_total_mae"] == 0.0
    assert summary["overall_mean_count_accuracy_pct"] == 100.0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["num_images"] == 1
