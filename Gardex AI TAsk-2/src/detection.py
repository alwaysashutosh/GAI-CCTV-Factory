"""Phase 5+: Candidate region extraction and detection orchestration."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np
import pandas as pd

from src.config import (
    ANNOTATED_DIR,
    DETECTION_FEATURES_CSV,
    DETECTION_SUMMARY_CSV,
    DETECTION_SUMMARY_JSON,
    DETECTIONS_CSV,
    DETECTIONS_JSON,
    DUPLICATE_CONTAINMENT_THRESHOLD,
    DUPLICATE_IOU_THRESHOLD,
    FRAGMENT_CONTAINMENT_THRESHOLD,
    FRAGMENT_IOU_THRESHOLD,
    FRAGMENT_MAX_AREA_RATIO,
    FRAGMENT_MIN_CIRCULARITY,
    INCLUDE_GREEN_APPLE_MASK,
    INCLUDE_GREEN_APPLE_RULE,
    MASKS_DIR,
    MAX_CONTOUR_AREA_RATIO,
    MAX_DETECTION_AREA_RATIO,
    MIN_CONTOUR_AREA_PX,
    MIN_CONTOUR_AREA_RATIO,
    MIN_DETECTION_AREA_RATIO,
    REPORTS_DIR,
)
from src.image_io import list_image_files
from src.segmentation import (
    CleanedSegmentationMasks,
    clean_segmentation_masks,
    create_colour_masks,
    save_segmentation_masks,
)

if TYPE_CHECKING:
    from src.classification import ClassificationResult
    from src.features import CandidateFeatures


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


@dataclass(frozen=True)
class FruitDetection:
    """Final accepted fruit detection in original image coordinates."""

    image_name: str
    detection_id: int
    label: str
    predicted_class: str
    confidence_or_score: float
    x: int
    y: int
    width: int
    height: int
    area: float
    source_mask: str
    reason: str

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def to_record(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ImageDetectionResult:
    """Complete Phase 9 output for one processed image."""

    image_name: str
    detections: list[FruitDetection]
    unknown_candidates: list["ClassificationResult"]
    candidate_features: list["CandidateFeatures"]
    apple_count: int
    orange_count: int
    unknown_count: int
    total_fruit_count: int
    processing_time_ms: float
    annotated_bgr: np.ndarray
    cleaned_masks: CleanedSegmentationMasks


def _bbox_iou_and_containment(
    bbox_a: tuple[int, int, int, int],
    bbox_b: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Return (IoU, intersection / min_bbox_area) for two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = bbox_a
    bx1, by1, bw, bh = bbox_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = float(inter_w * inter_h)
    if inter_area <= 0.0:
        return 0.0, 0.0

    area_a = float(max(1, aw * ah))
    area_b = float(max(1, bw * bh))
    union_area = area_a + area_b - inter_area
    iou = inter_area / union_area if union_area > 0.0 else 0.0
    containment = inter_area / min(area_a, area_b)
    return float(iou), float(containment)


def _scale_bbox_to_original(
    bbox: tuple[int, int, int, int],
    scale_factor: float,
    orig_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Map a bounding box from preprocessed coordinates back to original image pixels."""
    orig_w, orig_h = orig_size
    inv = 1.0 / scale_factor if scale_factor > 1e-6 else 1.0
    x, y, w, h = bbox
    ox = max(0, min(orig_w - 1, int(round(x * inv))))
    oy = max(0, min(orig_h - 1, int(round(y * inv))))
    ow = max(1, min(orig_w - ox, int(round(w * inv))))
    oh = max(1, min(orig_h - oy, int(round(h * inv))))
    return (ox, oy, ow, oh)


def reconcile_and_filter_detections(
    features_list: Sequence["CandidateFeatures"],
    classifications: Sequence["ClassificationResult"],
    processed_shape: tuple[int, int],
    original_size: tuple[int, int],
    scale_factor: float,
    image_name: str = "",
) -> tuple[list[FruitDetection], list["ClassificationResult"]]:
    """Filter invalid/unknown regions, deduplicate cross-mask & watershed fragments, and label.

    Counting rules:
    - Candidates classified as 'unknown' are excluded from class totals and returned separately.
    - Candidates smaller than MIN_DETECTION_AREA_RATIO or larger than MAX_DETECTION_AREA_RATIO
      of the processed image area are rejected as noise or background floods.
    - Overlapping detections across masks (IoU >= DUPLICATE_IOU_THRESHOLD or
      containment >= DUPLICATE_CONTAINMENT_THRESHOLD) keep the stronger/larger candidate.
    - Same-class fragmented watershed splits with high overlap/containment are collapsed once.
    - Accepted detections are sorted top-to-bottom, left-to-right and assigned stable labels
      (Apple 1, Apple 2, ..., Orange 1, Orange 2, ...).
    """
    proc_area = float(processed_shape[0] * processed_shape[1])
    min_det_area = MIN_DETECTION_AREA_RATIO * proc_area
    max_det_area = MAX_DETECTION_AREA_RATIO * proc_area

    accepted_pool: list[tuple["CandidateFeatures", "ClassificationResult"]] = []
    unknown_list: list["ClassificationResult"] = []

    for feat, cls_res in zip(features_list, classifications):
        if cls_res.predicted_class not in ("apple", "orange"):
            unknown_list.append(cls_res)
            continue
        if feat.area < min_det_area or feat.area > max_det_area:
            unknown_list.append(cls_res)
            continue
        accepted_pool.append((feat, cls_res))

    # Prefer larger, higher-confidence detections when suppressing duplicates/fragments.
    accepted_pool.sort(
        key=lambda item: (item[0].area * item[1].confidence, item[0].area),
        reverse=True,
    )

    kept: list[tuple["CandidateFeatures", "ClassificationResult"]] = []
    for feat_c, cls_c in accepted_pool:
        bbox_c = (feat_c.x, feat_c.y, feat_c.width, feat_c.height)
        is_duplicate = False
        for feat_k, cls_k in kept:
            bbox_k = (feat_k.x, feat_k.y, feat_k.width, feat_k.height)
            iou, containment = _bbox_iou_and_containment(bbox_c, bbox_k)

            # Cross-mask or heavy overlap duplicate prevention.
            if iou >= DUPLICATE_IOU_THRESHOLD or containment >= DUPLICATE_CONTAINMENT_THRESHOLD:
                is_duplicate = True
                break

            # Same-class watershed fragment prevention (avoids double-counting split fruit pieces).
            if cls_c.predicted_class == cls_k.predicted_class and (
                containment >= FRAGMENT_CONTAINMENT_THRESHOLD or iou >= FRAGMENT_IOU_THRESHOLD
            ):
                if (
                    min(feat_c.circularity, feat_k.circularity) < FRAGMENT_MIN_CIRCULARITY
                    or feat_c.area < FRAGMENT_MAX_AREA_RATIO * feat_k.area
                ):
                    is_duplicate = True
                    break

        if not is_duplicate:
            kept.append((feat_c, cls_c))

    # Sort deterministically top-to-bottom, left-to-right for stable detection IDs and labels.
    kept.sort(key=lambda item: (item[0].y, item[0].x))

    inv_area_scale = 1.0 / (scale_factor * scale_factor) if scale_factor > 1e-6 else 1.0
    apple_idx = 0
    orange_idx = 0
    final_detections: list[FruitDetection] = []

    for det_id, (feat, cls_res) in enumerate(kept, start=1):
        if cls_res.predicted_class == "apple":
            apple_idx += 1
            label = f"Apple {apple_idx}"
        else:
            orange_idx += 1
            label = f"Orange {orange_idx}"

        ox, oy, ow, oh = _scale_bbox_to_original(
            (feat.x, feat.y, feat.width, feat.height),
            scale_factor=scale_factor,
            orig_size=original_size,
        )
        final_detections.append(
            FruitDetection(
                image_name=image_name,
                detection_id=det_id,
                label=label,
                predicted_class=cls_res.predicted_class,
                confidence_or_score=round(cls_res.confidence, 4),
                x=ox,
                y=oy,
                width=ow,
                height=oh,
                area=round(feat.area * inv_area_scale, 2),
                source_mask=feat.source_mask,
                reason=cls_res.reason,
            )
        )

    return final_detections, unknown_list


def detect_fruits_in_image(
    image_or_path: np.ndarray | str | Path,
    image_name: str | None = None,
    include_green_apples: bool = INCLUDE_GREEN_APPLE_MASK,
    include_green_apple_rule: bool = INCLUDE_GREEN_APPLE_RULE,
    use_watershed: bool = True,
) -> ImageDetectionResult:
    """Run the complete classical CV pipeline (Phases 2-9) on a single image."""
    from src.classification import classify_candidates
    from src.features import extract_features_for_candidates
    from src.preprocessing import preprocess_image
    from src.visualization import draw_final_detections
    from src.watershed import segment_watershed_candidates

    t0 = time.perf_counter()
    resolved_name = (
        image_name
        if image_name is not None
        else (Path(image_or_path).name if isinstance(image_or_path, (str, Path)) else "memory_image.png")
    )

    # Phase 2: Validate, resize if large, blur, and convert to HSV/LAB.
    prep = preprocess_image(image_or_path)
    # Phase 3 & 4: Colour masking + morphological cleaning.
    raw_masks = create_colour_masks(prep, include_green_apples=include_green_apples)
    cleaned_masks = clean_segmentation_masks(raw_masks)

    # Phase 5 & 6: Extract candidate regions (with watershed separation by default).
    if use_watershed:
        candidates, _ = segment_watershed_candidates(prep, cleaned_masks, include_combined=False)
    else:
        candidates, _ = extract_candidate_regions(cleaned_masks)

    # Phase 7 & 8: Masked feature extraction + transparent rule-based classification.
    features = extract_features_for_candidates(candidates, prep, image_name=resolved_name)
    classifications = classify_candidates(
        features,
        include_green_apple_rule=include_green_apple_rule or include_green_apples,
    )

    # Phase 9: Reconcile duplicates, filter invalid regions, count, and annotate original BGR.
    detections, unknown_list = reconcile_and_filter_detections(
        features_list=features,
        classifications=classifications,
        processed_shape=(prep.processed_size[1], prep.processed_size[0]),
        original_size=prep.original_size,
        scale_factor=prep.scale_factor,
        image_name=resolved_name,
    )

    apple_count = sum(1 for d in detections if d.predicted_class == "apple")
    orange_count = sum(1 for d in detections if d.predicted_class == "orange")
    unknown_count = len(unknown_list)
    total_fruit_count = apple_count + orange_count

    annotated = draw_final_detections(
        prep.original_bgr,
        detections=detections,
        apple_count=apple_count,
        orange_count=orange_count,
        unknown_count=unknown_count,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return ImageDetectionResult(
        image_name=resolved_name,
        detections=detections,
        unknown_candidates=unknown_list,
        candidate_features=features,
        apple_count=apple_count,
        orange_count=orange_count,
        unknown_count=unknown_count,
        total_fruit_count=total_fruit_count,
        processing_time_ms=round(elapsed_ms, 2),
        annotated_bgr=annotated,
        cleaned_masks=cleaned_masks,
    )


def run_detection_pipeline(
    input_path: str | Path,
    output_dir: str | Path = ANNOTATED_DIR,
    reports_dir: str | Path = REPORTS_DIR,
    save_masks: bool = False,
    recursive: bool = False,
    include_green_apples: bool = INCLUDE_GREEN_APPLE_MASK,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Phase 9 end-to-end detection on a single image or directory and export reports."""
    target = Path(input_path)
    out_dir = Path(output_dir)
    rep_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_image_files(target, recursive=recursive)
    base_dir = target if target.is_dir() else target.parent

    all_detection_rows: list[dict[str, object]] = []
    all_feature_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for img_path in image_paths:
        rel_name = img_path.relative_to(base_dir).as_posix() if target.is_dir() else img_path.name
        stem = rel_name.rsplit(".", 1)[0].replace("/", "_")

        result = detect_fruits_in_image(
            img_path,
            image_name=rel_name,
            include_green_apples=include_green_apples,
        )

        # Preserve .png/.jpg output extension cleanly (default .png if exotic).
        out_ext = img_path.suffix.lower() if img_path.suffix.lower() in (".png", ".jpg", ".jpeg") else ".png"
        annotated_path = out_dir / f"{stem}_detected{out_ext}"
        cv2.imwrite(str(annotated_path), result.annotated_bgr)

        if save_masks:
            from src.segmentation import SegmentationMasks

            save_segmentation_masks(
                SegmentationMasks(
                    apple_mask=result.cleaned_masks.apple_mask,
                    orange_mask=result.cleaned_masks.orange_mask,
                    combined_mask=result.cleaned_masks.combined_mask,
                    overlap_mask=result.cleaned_masks.overlap_mask,
                ),
                stem=f"final_{stem}",
                masks_dir=MASKS_DIR,
            )

        all_detection_rows.extend(d.to_record() for d in result.detections)
        all_feature_rows.extend(f.to_dict() for f in result.candidate_features)
        summary_rows.append(
            {
                "image_name": rel_name,
                "apple_count": result.apple_count,
                "orange_count": result.orange_count,
                "unknown_count": result.unknown_count,
                "total_fruit_count": result.total_fruit_count,
                "processing_time_ms": result.processing_time_ms,
                "annotated_image": annotated_path.as_posix(),
            }
        )

    det_df = pd.DataFrame(
        all_detection_rows,
        columns=[
            "image_name",
            "detection_id",
            "label",
            "predicted_class",
            "confidence_or_score",
            "x",
            "y",
            "width",
            "height",
            "area",
            "source_mask",
            "reason",
        ],
    )
    summary_df = pd.DataFrame(summary_rows)
    features_df = pd.DataFrame(all_feature_rows)

    det_csv = rep_dir / DETECTIONS_CSV.name
    det_json = rep_dir / DETECTIONS_JSON.name
    sum_csv = rep_dir / DETECTION_SUMMARY_CSV.name
    sum_json = rep_dir / DETECTION_SUMMARY_JSON.name
    feat_csv = rep_dir / DETECTION_FEATURES_CSV.name

    det_df.to_csv(det_csv, index=False)
    det_json.write_text(json.dumps(all_detection_rows, indent=2), encoding="utf-8")
    summary_df.to_csv(sum_csv, index=False)
    sum_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    features_df.to_csv(feat_csv, index=False)

    return summary_df, det_df
