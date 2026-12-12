"""CLI entry point for the Classical Computer Vision Fruit Detection pipeline.

Currently implements Phase 1 (dataset inspection and validation).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    DATASET_SUMMARY_CSV,
    FRUITS360_APPLE_DIR,
    FRUITS360_ORANGE_DIR,
    FRUITS360_SUMMARY_CSV,
    GROUND_TRUTH_CSV,
    INTERMEDIATE_DIR,
    MIXED_IMAGES_DIR,
)
from src.image_io import inspect_directory, list_image_files
from src.visualization import save_sample_grid


def run_phase1_inspection(
    input_dir: Path = MIXED_IMAGES_DIR,
    ground_truth_path: Path = GROUND_TRUTH_CSV,
    summary_csv_path: Path = DATASET_SUMMARY_CSV,
    sample_grid_path: Path = INTERMEDIATE_DIR / "phase1_mixed_samples.png",
) -> pd.DataFrame:
    """Inspect input images, merge ground truth if available, and save reports and sample grid."""
    records = inspect_directory(input_dir, root_dir=input_dir)
    df = pd.DataFrame(records)

    if ground_truth_path.exists():
        gt_df = pd.read_csv(ground_truth_path)
        df = df.merge(gt_df, on="filename", how="left")

    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv_path, index=False)

    image_paths = list_image_files(input_dir)
    if image_paths:
        titles = [
            f"{p.name} ({'OK' if r['readable'] else 'UNREADABLE'})"
            for p, r in zip(image_paths, records)
        ]
        save_sample_grid(image_paths, sample_grid_path, titles=titles, cols=3)

    return df


def summarize_fruits360(
    apple_dir: Path = FRUITS360_APPLE_DIR,
    orange_dir: Path = FRUITS360_ORANGE_DIR,
    output_csv: Path = FRUITS360_SUMMARY_CSV,
) -> pd.DataFrame:
    """Summarize the downloaded Fruits-360 separate apple and orange subsets."""
    rows: list[dict[str, object]] = []
    for class_name, base_dir in (("apple", apple_dir), ("orange", orange_dir)):
        if not base_dir.exists():
            continue
        for variety_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
            images = list_image_files(variety_dir)
            sample_meta = inspect_directory(variety_dir)
            readable_count = sum(1 for r in sample_meta if r["readable"])
            widths = {r["width"] for r in sample_meta if r["readable"]}
            heights = {r["height"] for r in sample_meta if r["readable"]}
            rows.append(
                {
                    "fruit_class": class_name,
                    "variety": variety_dir.name,
                    "image_count": len(images),
                    "readable_count": readable_count,
                    "widths": ",".join(str(w) for w in sorted(widths)),
                    "heights": ",".join(str(h) for h in sorted(heights)),
                }
            )

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_csv, index=False)
    return summary_df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classical Computer Vision Fruit Detection (Phase 1: Dataset Inspection)"
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1],
        help="Pipeline phase to run (currently Phase 1 inspection).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=MIXED_IMAGES_DIR,
        help="Directory of input images to inspect.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.phase == 1:
        mixed_df = run_phase1_inspection(input_dir=args.input)
        print("=== Phase 1: Mixed Input Image Inspection ===")
        print(mixed_df.to_string(index=False))

        f360_df = summarize_fruits360()
        if not f360_df.empty:
            print("\n=== Fruits-360 Separate Apple & Orange Summary ===")
            grouped = f360_df.groupby("fruit_class").agg(
                varieties=("variety", "count"),
                total_images=("image_count", "sum"),
                readable_images=("readable_count", "sum"),
            )
            print(grouped.to_string())


if __name__ == "__main__":
    main()
