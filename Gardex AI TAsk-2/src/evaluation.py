"""Phase 10: Quantitative evaluation against ground-truth counts and Fruits-360 subsets."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.classification import classify_candidates
from src.config import (
    DATASET_DIR,
    EVALUATION_RESULTS_CSV,
    EVALUATION_SUMMARY_JSON,
    FRUITS360_APPLE_DIR,
    FRUITS360_EVAL_CSV,
    FRUITS360_ORANGE_DIR,
    GROUND_TRUTH_CSV,
    INCLUDE_GREEN_APPLE_MASK,
)
from src.detection import detect_fruits_in_image, extract_candidate_regions
from src.features import extract_features_for_candidates
from src.preprocessing import preprocess_image
from src.segmentation import clean_segmentation_masks, create_colour_masks


def compute_count_accuracy_pct(predicted: int, ground_truth: int) -> float:
    """Compute per-image count accuracy: max(0, 1 - |pred - gt| / gt) * 100.

    Returns 100.0 when both predicted and ground_truth are 0, and 0.0 when gt == 0 and pred > 0.
    """
    if ground_truth <= 0:
        return 100.0 if predicted == 0 else 0.0
    error_ratio = abs(predicted - ground_truth) / float(ground_truth)
    return round(max(0.0, 1.0 - error_ratio) * 100.0, 2)


def evaluate_mixed_dataset(
    dataset_dir: str | Path = DATASET_DIR,
    ground_truth_csv: str | Path = GROUND_TRUTH_CSV,
    output_csv: str | Path = EVALUATION_RESULTS_CSV,
    output_json: str | Path = EVALUATION_SUMMARY_JSON,
    include_green_apples: bool = INCLUDE_GREEN_APPLE_MASK,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run full detection across split images and compare counts to recorded ground truth."""
    gt_path = Path(ground_truth_csv)
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {gt_path}")

    gt_df = pd.read_csv(gt_path)
    base_dir = Path(dataset_dir)

    rows: list[dict[str, object]] = []
    for _, gt_row in gt_df.iterrows():
        filename = str(gt_row["filename"])
        split = str(gt_row["split"])
        img_path = base_dir / split / filename
        if not img_path.exists():
            raise FileNotFoundError(f"Dataset split image not found: {img_path}")

        res = detect_fruits_in_image(
            img_path,
            image_name=f"{split}/{filename}",
            include_green_apples=include_green_apples,
        )
        gt_apple = int(gt_row["apple_count"])
        gt_orange = int(gt_row["orange_count"])
        gt_total = int(gt_row["total_count"])

        apple_err = abs(res.apple_count - gt_apple)
        orange_err = abs(res.orange_count - gt_orange)
        total_err = abs(res.total_fruit_count - gt_total)

        rows.append(
            {
                "image_name": f"{split}/{filename}",
                "split": split,
                "gt_apple": gt_apple,
                "pred_apple": res.apple_count,
                "apple_abs_err": apple_err,
                "gt_orange": gt_orange,
                "pred_orange": res.orange_count,
                "orange_abs_err": orange_err,
                "pred_unknown": res.unknown_count,
                "gt_total": gt_total,
                "pred_total": res.total_fruit_count,
                "total_abs_err": total_err,
                "total_count_accuracy_pct": compute_count_accuracy_pct(
                    res.total_fruit_count, gt_total
                ),
                "processing_time_ms": res.processing_time_ms,
                "notes": str(gt_row.get("notes", "")),
            }
        )

    eval_df = pd.DataFrame(rows)
    out_csv_path = Path(output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(out_csv_path, index=False)

    split_summary: dict[str, dict[str, float]] = {}
    for split_name, grp in eval_df.groupby("split"):
        split_summary[str(split_name)] = {
            "images": int(len(grp)),
            "mean_apple_mae": round(float(grp["apple_abs_err"].mean()), 2),
            "mean_orange_mae": round(float(grp["orange_abs_err"].mean()), 2),
            "mean_total_mae": round(float(grp["total_abs_err"].mean()), 2),
            "mean_count_accuracy_pct": round(float(grp["total_count_accuracy_pct"].mean()), 2),
            "mean_time_ms": round(float(grp["processing_time_ms"].mean()), 2),
        }

    summary_payload: dict[str, object] = {
        "evaluation_scope": (
            "Image-level class count comparison against dataset/ground_truth.csv. "
            "Bounding-box mAP is not reported because manual box annotations are not present."
        ),
        "include_green_apples": include_green_apples,
        "num_images": int(len(eval_df)),
        "overall_apple_mae": round(float(eval_df["apple_abs_err"].mean()), 2),
        "overall_orange_mae": round(float(eval_df["orange_abs_err"].mean()), 2),
        "overall_total_mae": round(float(eval_df["total_abs_err"].mean()), 2),
        "overall_mean_count_accuracy_pct": round(
            float(eval_df["total_count_accuracy_pct"].mean()), 2
        ),
        "mean_processing_time_ms": round(float(eval_df["processing_time_ms"].mean()), 2),
        "by_split": split_summary,
    }

    out_json_path = Path(output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return eval_df, summary_payload


def evaluate_fruits360_varieties(
    varieties: Sequence[tuple[str, Path]] | None = None,
    max_per_variety: int = 50,
    output_csv: str | Path = FRUITS360_EVAL_CSV,
    include_green_apple_rule: bool = False,
) -> pd.DataFrame:
    """Evaluate single-fruit rule-based classification on isolated Fruits-360 varieties."""
    if varieties is None:
        varieties = [
            ("apple", FRUITS360_APPLE_DIR / "Apple Red 1"),
            ("apple", FRUITS360_APPLE_DIR / "Apple Red Delicious 1"),
            ("apple", FRUITS360_APPLE_DIR / "Apple Crimson Snow 1"),
            ("apple", FRUITS360_APPLE_DIR / "Apple Red Yellow 1"),
            ("apple", FRUITS360_APPLE_DIR / "Apple Golden 1"),
            ("apple", FRUITS360_APPLE_DIR / "Apple Granny Smith 1"),
            ("orange", FRUITS360_ORANGE_DIR / "Orange 1"),
            ("orange", FRUITS360_ORANGE_DIR / "Orange 2"),
        ]

    rows: list[dict[str, object]] = []
    for true_class, folder in varieties:
        if not folder.exists():
            continue
        files = sorted(glob.glob(str(folder / "*.jpg")))[:max_per_variety]
        if not files:
            continue

        correct = 0
        wrong = 0
        unknown = 0
        for file_path in files:
            prep = preprocess_image(file_path, max_side=None, kernel_size=(3, 3))
            masks = create_colour_masks(prep, include_green_apples=include_green_apple_rule)
            cleaned = clean_segmentation_masks(masks, open_kernel_size=3, close_kernel_size=5)
            cands, _ = extract_candidate_regions(cleaned, min_area=200.0)
            if not cands:
                unknown += 1
                continue
            largest = max(cands, key=lambda c: c.area)
            feats = extract_features_for_candidates([largest], prep, image_name=Path(file_path).name)
            cls_res = classify_candidates(
                feats, include_green_apple_rule=include_green_apple_rule
            )[0]
            if cls_res.predicted_class == true_class:
                correct += 1
            elif cls_res.predicted_class == "unknown":
                unknown += 1
            else:
                wrong += 1

        total = len(files)
        rows.append(
            {
                "variety": folder.name,
                "true_class": true_class,
                "samples": total,
                "correct": correct,
                "wrong": wrong,
                "unknown": unknown,
                "accuracy_pct": round(100.0 * correct / float(total), 2),
            }
        )

    df = pd.DataFrame(rows)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df
