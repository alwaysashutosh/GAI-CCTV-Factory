"""CLI entry point for the Classical Computer Vision Fruit Detection pipeline.

Currently implements Phase 1 (dataset inspection and validation).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.classification import classify_candidates, export_classification_csv
from src.config import (
    ANNOTATED_DIR,
    CLASSIFICATION_REPORT_CSV,
    CONTOUR_INTERMEDIATE_DIR,
    DATASET_DIR,
    DATASET_SUMMARY_CSV,
    FEATURES_REPORT_CSV,
    FRUITS360_APPLE_DIR,
    FRUITS360_ORANGE_DIR,
    FRUITS360_SUMMARY_CSV,
    GROUND_TRUTH_CSV,
    INCLUDE_GREEN_APPLE_MASK,
    INTERMEDIATE_DIR,
    MIXED_IMAGES_DIR,
    PREPROCESS_INTERMEDIATE_DIR,
    REPORTS_DIR,
    WATERSHED_INTERMEDIATE_DIR,
)
from src.detection import (
    candidates_to_records,
    extract_candidate_regions,
    run_detection_pipeline,
)
from src.evaluation import evaluate_fruits360_varieties, evaluate_mixed_dataset
from src.features import export_features_csv, extract_features_for_candidates
from src.image_io import inspect_directory, inspect_image, list_image_files
from src.preprocessing import preprocess_image, save_preprocessing_visualizations
from src.segmentation import (
    clean_segmentation_masks,
    count_mask_components,
    create_colour_masks,
    save_morphology_comparison,
    save_segmentation_masks,
)
from src.visualization import draw_contour_candidates, save_sample_grid
from src.watershed import save_watershed_debug_visualizations, segment_watershed_candidates


def run_phase1_inspection(
    input_dir: Path = MIXED_IMAGES_DIR,
    ground_truth_path: Path = GROUND_TRUTH_CSV,
    summary_csv_path: Path = DATASET_SUMMARY_CSV,
    sample_grid_path: Path = INTERMEDIATE_DIR / "phase1_mixed_samples.png",
    recursive: bool = False,
) -> pd.DataFrame:
    """Inspect input images, merge ground truth if available, and save reports and sample grid."""
    records = inspect_directory(input_dir, root_dir=input_dir, recursive=recursive)
    df = pd.DataFrame(records)

    if ground_truth_path.exists():
        gt_df = pd.read_csv(ground_truth_path)
        df = df.merge(gt_df, on="filename", how="left")

    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv_path, index=False)

    image_paths = list_image_files(input_dir, recursive=recursive)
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
    sample_per_variety: int = 5,
) -> pd.DataFrame:
    """Summarize the downloaded Fruits-360 separate apple and orange subsets."""
    rows: list[dict[str, object]] = []
    for class_name, base_dir in (("apple", apple_dir), ("orange", orange_dir)):
        if not base_dir.exists():
            continue
        for variety_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
            images = list_image_files(variety_dir)
            checked = images if sample_per_variety <= 0 else images[:sample_per_variety]
            sample_meta = [asdict(inspect_image(p, root_dir=variety_dir)) for p in checked]
            readable_count = sum(1 for r in sample_meta if r["readable"])
            widths = {r["width"] for r in sample_meta if r["readable"]}
            heights = {r["height"] for r in sample_meta if r["readable"]}
            rows.append(
                {
                    "fruit_class": class_name,
                    "variety": variety_dir.name,
                    "image_count": len(images),
                    "checked_sample_count": len(checked),
                    "checked_readable_count": readable_count,
                    "widths": ",".join(str(w) for w in sorted(widths)),
                    "heights": ",".join(str(h) for h in sorted(heights)),
                }
            )

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_csv, index=False)
    return summary_df


def run_phase2_preprocessing(
    input_dir: Path = DATASET_DIR,
    output_dir: Path = PREPROCESS_INTERMEDIATE_DIR,
    summary_csv_path: Path = REPORTS_DIR / "phase2_preprocessing_summary.csv",
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 2 preprocessing on all readable images and save intermediate visualizations."""
    files = list_image_files(input_dir, recursive=recursive)
    rows: list[dict[str, object]] = []
    for img_path in files:
        rel_stem = (
            img_path.relative_to(input_dir).with_suffix("").as_posix().replace("/", "_")
            if input_dir.is_dir()
            else img_path.stem
        )
        try:
            prep = preprocess_image(img_path)
            saved = save_preprocessing_visualizations(prep, stem=rel_stem, output_dir=output_dir)
            rows.append(
                {
                    "filename": img_path.name,
                    "relative_path": img_path.relative_to(input_dir).as_posix()
                    if input_dir.is_dir()
                    else img_path.name,
                    "status": "ok",
                    "orig_width": prep.original_size[0],
                    "orig_height": prep.original_size[1],
                    "proc_width": prep.processed_size[0],
                    "proc_height": prep.processed_size[1],
                    "scale_factor": round(prep.scale_factor, 4),
                    "saved_artifacts": len(saved),
                    "error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "filename": img_path.name,
                    "relative_path": img_path.relative_to(input_dir).as_posix()
                    if input_dir.is_dir()
                    else img_path.name,
                    "status": "error",
                    "orig_width": None,
                    "orig_height": None,
                    "proc_width": None,
                    "proc_height": None,
                    "scale_factor": None,
                    "saved_artifacts": 0,
                    "error": str(exc),
                }
            )

    df = pd.DataFrame(rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv_path, index=False)
    return df


def run_phase3_segmentation(
    input_dir: Path = DATASET_DIR,
    summary_csv_path: Path = REPORTS_DIR / "phase3_segmentation_summary.csv",
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 3 colour mask generation on all dataset images and save masks + overlays."""
    files = list_image_files(input_dir, recursive=recursive)
    rows: list[dict[str, object]] = []
    for img_path in files:
        rel_stem = (
            img_path.relative_to(input_dir).with_suffix("").as_posix().replace("/", "_")
            if input_dir.is_dir()
            else img_path.stem
        )
        prep = preprocess_image(img_path)
        masks = create_colour_masks(prep)
        save_segmentation_masks(masks, stem=rel_stem, bgr_for_overlay=prep.resized_bgr)

        total_px = float(masks.combined_mask.size)
        rows.append(
            {
                "filename": img_path.name,
                "relative_path": img_path.relative_to(input_dir).as_posix()
                if input_dir.is_dir()
                else img_path.name,
                "mask_width": masks.combined_mask.shape[1],
                "mask_height": masks.combined_mask.shape[0],
                "apple_pct": round(100.0 * float((masks.apple_mask > 0).sum()) / total_px, 2),
                "orange_pct": round(100.0 * float((masks.orange_mask > 0).sum()) / total_px, 2),
                "combined_pct": round(100.0 * float((masks.combined_mask > 0).sum()) / total_px, 2),
                "overlap_pct": round(100.0 * float((masks.overlap_mask > 0).sum()) / total_px, 2),
            }
        )

    df = pd.DataFrame(rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv_path, index=False)
    return df


def run_phase4_morphology(
    input_dir: Path = DATASET_DIR,
    summary_csv_path: Path = REPORTS_DIR / "phase4_morphology_summary.csv",
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 4 morphological mask cleaning and save before-and-after comparisons."""
    files = list_image_files(input_dir, recursive=recursive)
    rows: list[dict[str, object]] = []
    for img_path in files:
        rel_stem = (
            img_path.relative_to(input_dir).with_suffix("").as_posix().replace("/", "_")
            if input_dir.is_dir()
            else img_path.stem
        )
        prep = preprocess_image(img_path)
        raw_masks = create_colour_masks(prep)
        cleaned = clean_segmentation_masks(raw_masks)
        save_morphology_comparison(raw_masks, cleaned, stem=rel_stem)

        raw_a_cc, raw_a_tiny = count_mask_components(raw_masks.apple_mask)
        cln_a_cc, cln_a_tiny = count_mask_components(cleaned.apple_mask)
        raw_o_cc, raw_o_tiny = count_mask_components(raw_masks.orange_mask)
        cln_o_cc, cln_o_tiny = count_mask_components(cleaned.orange_mask)

        rows.append(
            {
                "filename": img_path.name,
                "relative_path": img_path.relative_to(input_dir).as_posix()
                if input_dir.is_dir()
                else img_path.name,
                "open_kernel": cleaned.open_kernel_size,
                "close_kernel": cleaned.close_kernel_size,
                "raw_apple_cc": raw_a_cc,
                "raw_apple_tiny": raw_a_tiny,
                "clean_apple_cc": cln_a_cc,
                "clean_apple_tiny": cln_a_tiny,
                "raw_orange_cc": raw_o_cc,
                "raw_orange_tiny": raw_o_tiny,
                "clean_orange_cc": cln_o_cc,
                "clean_orange_tiny": cln_o_tiny,
            }
        )

    df = pd.DataFrame(rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv_path, index=False)
    return df


def run_phase5_contours(
    input_dir: Path = DATASET_DIR,
    debug_dir: Path = CONTOUR_INTERMEDIATE_DIR,
    summary_csv_path: Path = REPORTS_DIR / "phase5_contour_summary.csv",
    candidates_csv_path: Path = REPORTS_DIR / "phase5_candidates.csv",
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 5 contour/component extraction on cleaned masks and save debug images & CSVs."""
    files = list_image_files(input_dir, recursive=recursive)
    summary_rows: list[dict[str, object]] = []
    all_candidate_rows: list[dict[str, object]] = []

    for img_path in files:
        rel_path = (
            img_path.relative_to(input_dir).as_posix() if input_dir.is_dir() else img_path.name
        )
        rel_stem = (
            img_path.relative_to(input_dir).with_suffix("").as_posix().replace("/", "_")
            if input_dir.is_dir()
            else img_path.stem
        )
        prep = preprocess_image(img_path)
        raw_masks = create_colour_masks(prep)
        cleaned = clean_segmentation_masks(raw_masks)
        candidates, stats = extract_candidate_regions(cleaned)

        draw_contour_candidates(
            prep.resized_bgr,
            candidates,
            output_path=debug_dir / f"{rel_stem}_contours.png",
        )
        all_candidate_rows.extend(candidates_to_records(candidates, image_name=rel_path))
        summary_rows.append(
            {
                "filename": img_path.name,
                "relative_path": rel_path,
                **stats,
                "total_candidates": len(candidates),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv_path, index=False)

    candidates_df = pd.DataFrame(all_candidate_rows)
    candidates_df.to_csv(candidates_csv_path, index=False)
    return summary_df


def run_phase6_watershed(
    input_dir: Path = DATASET_DIR,
    debug_dir: Path = WATERSHED_INTERMEDIATE_DIR,
    summary_csv_path: Path = REPORTS_DIR / "phase6_watershed_summary.csv",
    candidates_csv_path: Path = REPORTS_DIR / "phase6_watershed_candidates.csv",
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 6 watershed separation on class masks (and evaluate combined mask)."""
    files = list_image_files(input_dir, recursive=recursive)
    summary_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []

    for img_path in files:
        rel_path = (
            img_path.relative_to(input_dir).as_posix() if input_dir.is_dir() else img_path.name
        )
        rel_stem = (
            img_path.relative_to(input_dir).with_suffix("").as_posix().replace("/", "_")
            if input_dir.is_dir()
            else img_path.stem
        )
        prep = preprocess_image(img_path)
        raw_masks = create_colour_masks(prep)
        cleaned = clean_segmentation_masks(raw_masks)
        _, contour_stats = extract_candidate_regions(cleaned)
        ws_candidates, ws_results = segment_watershed_candidates(
            prep, cleaned, include_combined=True
        )

        for key in ("apple_mask", "orange_mask", "combined_mask"):
            save_watershed_debug_visualizations(
                prep.resized_bgr,
                ws_results[key],
                stem=rel_stem,
                output_dir=debug_dir,
            )

        candidate_rows.extend(candidates_to_records(ws_candidates, image_name=rel_path))
        apple_ws = ws_results["apple_mask"]
        orange_ws = ws_results["orange_mask"]
        combined_ws = ws_results["combined_mask"]
        summary_rows.append(
            {
                "filename": img_path.name,
                "relative_path": rel_path,
                "contour_apple": contour_stats["accepted_apple_candidates"],
                "ws_apple": len(apple_ws.candidates),
                "contour_orange": contour_stats["accepted_orange_candidates"],
                "ws_orange": len(orange_ws.candidates),
                "ws_separate_total": len(ws_candidates),
                "ws_combined_total": len(combined_ws.candidates),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv_path, index=False)

    candidates_df = pd.DataFrame(candidate_rows)
    candidates_df.to_csv(candidates_csv_path, index=False)
    return summary_df


def run_phase7_features(
    input_dir: Path = DATASET_DIR,
    features_csv_path: Path = FEATURES_REPORT_CSV,
    summary_csv_path: Path = REPORTS_DIR / "phase7_feature_summary.csv",
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 7 feature extraction on watershed candidates and export CSVs."""
    files = list_image_files(input_dir, recursive=recursive)
    all_features = []
    summary_rows: list[dict[str, object]] = []

    for img_path in files:
        rel_path = (
            img_path.relative_to(input_dir).as_posix() if input_dir.is_dir() else img_path.name
        )
        prep = preprocess_image(img_path)
        raw_masks = create_colour_masks(prep)
        cleaned = clean_segmentation_masks(raw_masks)
        ws_candidates, _ = segment_watershed_candidates(prep, cleaned, include_combined=False)
        feats = extract_features_for_candidates(ws_candidates, prep, image_name=rel_path)
        all_features.extend(feats)

        apple_feats = [f for f in feats if f.source_mask == "apple_mask"]
        orange_feats = [f for f in feats if f.source_mask == "orange_mask"]
        summary_rows.append(
            {
                "filename": img_path.name,
                "relative_path": rel_path,
                "candidate_count": len(feats),
                "apple_mask_cands": len(apple_feats),
                "orange_mask_cands": len(orange_feats),
                "mean_circularity": round(
                    sum(f.circularity for f in feats) / len(feats), 4
                )
                if feats
                else 0.0,
                "mean_solidity": round(sum(f.solidity for f in feats) / len(feats), 4)
                if feats
                else 0.0,
            }
        )

    export_features_csv(all_features, features_csv_path)
    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv_path, index=False)
    return summary_df


def run_phase8_classification(
    input_dir: Path = DATASET_DIR,
    classification_csv_path: Path = CLASSIFICATION_REPORT_CSV,
    summary_csv_path: Path = REPORTS_DIR / "phase8_classification_summary.csv",
    ground_truth_path: Path = GROUND_TRUTH_CSV,
    recursive: bool = True,
) -> pd.DataFrame:
    """Run Phase 8 rule-based classification on watershed candidates and compare with ground truth."""
    files = list_image_files(input_dir, recursive=recursive)
    all_results = []
    summary_rows: list[dict[str, object]] = []

    for img_path in files:
        rel_path = (
            img_path.relative_to(input_dir).as_posix() if input_dir.is_dir() else img_path.name
        )
        prep = preprocess_image(img_path)
        raw_masks = create_colour_masks(prep)
        cleaned = clean_segmentation_masks(raw_masks)
        ws_candidates, _ = segment_watershed_candidates(prep, cleaned, include_combined=False)
        feats = extract_features_for_candidates(ws_candidates, prep, image_name=rel_path)
        results = classify_candidates(feats)
        all_results.extend(results)

        pred_apple = sum(1 for r in results if r.predicted_class == "apple")
        pred_orange = sum(1 for r in results if r.predicted_class == "orange")
        pred_unknown = sum(1 for r in results if r.predicted_class == "unknown")
        summary_rows.append(
            {
                "filename": img_path.name,
                "relative_path": rel_path,
                "total_candidates": len(results),
                "pred_apple": pred_apple,
                "pred_orange": pred_orange,
                "pred_unknown": pred_unknown,
            }
        )

    export_classification_csv(all_results, classification_csv_path)
    summary_df = pd.DataFrame(summary_rows)
    if ground_truth_path.exists():
        gt_df = pd.read_csv(ground_truth_path)[
            ["filename", "split", "apple_count", "orange_count", "total_count"]
        ]
        summary_df = summary_df.merge(gt_df, on="filename", how="left")

    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv_path, index=False)
    return summary_df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classical Computer Vision Fruit Detection Pipeline"
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=9,
        choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        help="Pipeline phase to run (1-8 intermediate phases, 9=full detection [default], 10=evaluation).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input image file or directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ANNOTATED_DIR,
        help="Output directory for annotated images (used by phase 9).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPORTS_DIR,
        help="Directory for CSV/JSON detection reports (used by phase 9).",
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Also save individual class masks during phase 9 detection.",
    )
    parser.add_argument(
        "--include-green",
        action="store_true",
        help="Enable optional green-apple HSV/classification rule during phase 9.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search subdirectories under --input.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.phase == 1:
        input_path = args.input if args.input is not None else MIXED_IMAGES_DIR
        mixed_df = run_phase1_inspection(input_dir=input_path, recursive=args.recursive)
        print("=== Phase 1: Mixed Input Image Inspection ===")
        print(mixed_df.to_string(index=False))

        f360_df = summarize_fruits360()
        if not f360_df.empty:
            print("\n=== Fruits-360 Separate Apple & Orange Summary ===")
            grouped = f360_df.groupby("fruit_class").agg(
                varieties=("variety", "count"),
                total_images=("image_count", "sum"),
                checked_samples=("checked_sample_count", "sum"),
                checked_readable=("checked_readable_count", "sum"),
            )
            print(grouped.to_string())

            # Save a representative sample grid of 6 apple + 6 orange varieties
            sample_paths: list[Path] = []
            sample_titles: list[str] = []
            for cls_name, base_dir in (("apple", FRUITS360_APPLE_DIR), ("orange", FRUITS360_ORANGE_DIR)):
                if not base_dir.exists():
                    continue
                for vdir in sorted(p for p in base_dir.iterdir() if p.is_dir())[:6]:
                    imgs = list_image_files(vdir)
                    if imgs:
                        sample_paths.append(imgs[0])
                        sample_titles.append(f"{cls_name}: {vdir.name}")
            if sample_paths:
                save_sample_grid(
                    sample_paths,
                    INTERMEDIATE_DIR / "phase1_fruits360_samples.png",
                    titles=sample_titles,
                    cols=4,
                    figsize_per_cell=(3.2, 3.0),
                )
    elif args.phase == 2:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        prep_df = run_phase2_preprocessing(input_dir=input_path, recursive=recursive)
        print("=== Phase 2: Image Preprocessing Summary ===")
        print(prep_df.to_string(index=False))
    elif args.phase == 3:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        seg_df = run_phase3_segmentation(input_dir=input_path, recursive=recursive)
        print("=== Phase 3: Colour Mask Segmentation Summary ===")
        print(seg_df.to_string(index=False))
    elif args.phase == 4:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        morph_df = run_phase4_morphology(input_dir=input_path, recursive=recursive)
        print("=== Phase 4: Morphological Mask Cleaning Summary ===")
        print(morph_df.to_string(index=False))
    elif args.phase == 5:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        cnt_df = run_phase5_contours(input_dir=input_path, recursive=recursive)
        print("=== Phase 5: Contour & Candidate Summary ===")
        print(cnt_df.to_string(index=False))
    elif args.phase == 6:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        ws_df = run_phase6_watershed(input_dir=input_path, recursive=recursive)
        print("=== Phase 6: Watershed Separation Summary ===")
        print(ws_df.to_string(index=False))
    elif args.phase == 7:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        feat_df = run_phase7_features(input_dir=input_path, recursive=recursive)
        print("=== Phase 7: Candidate Feature Extraction Summary ===")
        print(feat_df.to_string(index=False))
    elif args.phase == 8:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        cls_df = run_phase8_classification(input_dir=input_path, recursive=recursive)
        print("=== Phase 8: Rule-Based Classification Summary ===")
        print(cls_df.to_string(index=False))
    elif args.phase == 9:
        input_path = args.input if args.input is not None else DATASET_DIR
        recursive = True if args.input is None else args.recursive
        summary_df, det_df = run_detection_pipeline(
            input_path=input_path,
            output_dir=args.output,
            reports_dir=args.reports_dir,
            save_masks=args.save_masks,
            recursive=recursive,
            include_green_apples=args.include_green or INCLUDE_GREEN_APPLE_MASK,
        )
        print("=== Phase 9: Fruit Detection Summary ===")
        print(summary_df.to_string(index=False))
        if not det_df.empty:
            print(f"\nTotal accepted detections: {len(det_df)}")
    elif args.phase == 10:
        eval_df, summary = evaluate_mixed_dataset(
            include_green_apples=args.include_green or INCLUDE_GREEN_APPLE_MASK,
        )
        print("=== Phase 10: Mixed Dataset Count Evaluation ===")
        print(eval_df.drop(columns=["notes"]).to_string(index=False))
        print(
            f"\nOverall MAE -> apple: {summary['overall_apple_mae']}, "
            f"orange: {summary['overall_orange_mae']}, total: {summary['overall_total_mae']} | "
            f"Mean count accuracy: {summary['overall_mean_count_accuracy_pct']}% | "
            f"Mean time: {summary['mean_processing_time_ms']} ms/image"
        )
        f360_eval = evaluate_fruits360_varieties(
            include_green_apple_rule=args.include_green or INCLUDE_GREEN_APPLE_MASK,
        )
        if not f360_eval.empty:
            print("\n=== Phase 10: Fruits-360 Isolated Classification Check ===")
            print(f360_eval.to_string(index=False))


if __name__ == "__main__":
    main()
