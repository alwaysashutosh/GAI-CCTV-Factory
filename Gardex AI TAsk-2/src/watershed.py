"""Phase 6: Touching-fruit separation via distance transform and OpenCV watershed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import (
    WATERSHED_BG_DILATE_ITERATIONS,
    WATERSHED_BG_DILATE_KERNEL,
    WATERSHED_DIST_BLUR_KERNEL,
    WATERSHED_INTERMEDIATE_DIR,
    WATERSHED_LOCAL_MAX_WINDOW,
    WATERSHED_MIN_PEAK_DIST_PX,
    WATERSHED_PEAK_SEPARATION_FACTOR,
    WATERSHED_REL_DIST_THRESHOLD,
    WATERSHED_SEED_RADIUS_PX,
    WATERSHED_TINY_HOLE_RATIO,
)
from src.detection import CandidateRegion, compute_area_bounds
from src.image_io import save_image
from src.preprocessing import PreprocessedImage
from src.segmentation import CleanedSegmentationMasks


@dataclass(frozen=True)
class WatershedResult:
    """Artifacts and extracted candidates from running watershed on one binary mask."""

    source_mask: str
    distance_map: np.ndarray
    sure_fg: np.ndarray
    sure_bg: np.ndarray
    unknown: np.ndarray
    markers_initial: np.ndarray
    markers_watershed: np.ndarray
    candidates: list[CandidateRegion]
    raw_region_count: int
    peak_centers: list[tuple[int, int, float]]  # (x, y, dist_radius)


def fill_small_interior_holes(
    binary_mask: np.ndarray,
    max_hole_ratio: float = WATERSHED_TINY_HOLE_RATIO,
) -> np.ndarray:
    """Fill tiny enclosed pinholes before distance transform while keeping inter-fruit gaps open."""
    if max_hole_ratio <= 0.0:
        return binary_mask.copy()

    inv = cv2.bitwise_not(binary_mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((inv > 0).astype(np.uint8))
    filled = binary_mask.copy()
    max_hole_area = max_hole_ratio * float(binary_mask.size)
    height, width = binary_mask.shape[:2]

    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        # Never fill background components touching the image border.
        if x == 0 or y == 0 or (x + w) >= width or (y + h) >= height:
            continue
        if float(area) <= max_hole_area:
            filled[labels == lbl] = 255
    return filled


def compute_distance_transform(
    binary_mask: np.ndarray,
    blur_kernel: tuple[int, int] = WATERSHED_DIST_BLUR_KERNEL,
    tiny_hole_ratio: float = WATERSHED_TINY_HOLE_RATIO,
) -> np.ndarray:
    """Compute smoothed Euclidean distance transform from the cleaned binary mask."""
    filled = fill_small_interior_holes(binary_mask, max_hole_ratio=tiny_hole_ratio)
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    if blur_kernel[0] > 1 and blur_kernel[1] > 1:
        dist = cv2.GaussianBlur(dist, blur_kernel, 0)
    return dist


def find_fruit_center_markers(
    binary_mask: np.ndarray,
    distance_map: np.ndarray,
    min_component_area: float,
    local_max_window: int = WATERSHED_LOCAL_MAX_WINDOW,
    rel_dist_threshold: float = WATERSHED_REL_DIST_THRESHOLD,
    min_peak_dist_px: float = WATERSHED_MIN_PEAK_DIST_PX,
    peak_separation_factor: float = WATERSHED_PEAK_SEPARATION_FACTOR,
    seed_radius_px: int = WATERSHED_SEED_RADIUS_PX,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Identify reliable distance-transform local maxima as sure-foreground seed markers."""
    sure_fg = np.zeros_like(binary_mask, dtype=np.uint8)
    win = local_max_window if local_max_window % 2 == 1 else local_max_window + 1
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))
    dilated_dist = cv2.dilate(distance_map, dil_kernel)

    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8), connectivity=8
    )

    accepted_peaks: list[tuple[int, int, float]] = []
    for lbl in range(1, num_cc):
        comp_area = float(cc_stats[lbl, cv2.CC_STAT_AREA])
        if comp_area < min_component_area:
            continue

        comp_mask = cc_labels == lbl
        comp_max = float((distance_map * comp_mask).max())
        if comp_max < min_peak_dist_px:
            continue

        # Local maxima within this connected component above both relative and absolute thresholds.
        peak_mask = (
            comp_mask
            & (distance_map == dilated_dist)
            & (distance_map >= rel_dist_threshold * comp_max)
            & (distance_map >= min_peak_dist_px)
        )
        ys, xs = np.where(peak_mask)
        candidates = sorted(
            [(float(distance_map[y, x]), int(x), int(y)) for y, x in zip(ys, xs)],
            reverse=True,
        )

        # Suppress secondary ripples inside the same fruit using geometric radius separation.
        comp_accepted: list[tuple[int, int, float]] = []
        for rad, px, py in candidates:
            if all(
                math.hypot(px - ax, py - ay) >= peak_separation_factor * (rad + ar)
                for ax, ay, ar in comp_accepted
            ):
                comp_accepted.append((px, py, rad))
        accepted_peaks.extend(comp_accepted)

    # Adaptive seed radius (clamped [seed_radius_px, 18]) spans small stem pits into the fruit body
    # while staying far from adjacent fruit boundaries; erode mask 1px so seeds stay strictly interior.
    safe_zone = cv2.erode(binary_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    for px, py, rad in accepted_peaks:
        sr = max(seed_radius_px, min(18, int(round(0.30 * rad))))
        cv2.circle(sure_fg, (px, py), sr, 255, -1)
    if np.any(safe_zone > 0):
        sure_fg = cv2.bitwise_and(sure_fg, safe_zone)

    # Guarantee any qualifying component with zero peaks still receives its max-distance center seed.
    for lbl in range(1, num_cc):
        if float(cc_stats[lbl, cv2.CC_STAT_AREA]) < min_component_area:
            continue
        comp_mask = cc_labels == lbl
        if np.any(sure_fg[comp_mask] > 0):
            continue
        masked_dist = np.where(comp_mask, distance_map, -1.0)
        py, px = np.unravel_index(int(np.argmax(masked_dist)), masked_dist.shape)
        rad = float(distance_map[py, px])
        if rad > 0.0:
            sr = max(2, min(seed_radius_px, int(rad)))
            cv2.circle(sure_fg, (int(px), int(py)), sr, 255, -1)
            accepted_peaks.append((int(px), int(py), rad))
    return sure_fg, accepted_peaks


def run_watershed_on_mask(
    bgr_image: np.ndarray,
    binary_mask: np.ndarray,
    source_mask: str,
    start_id: int = 1,
    min_area: float | None = None,
    max_area: float | None = None,
    rel_dist_threshold: float = WATERSHED_REL_DIST_THRESHOLD,
    min_peak_dist_px: float = WATERSHED_MIN_PEAK_DIST_PX,
    peak_separation_factor: float = WATERSHED_PEAK_SEPARATION_FACTOR,
) -> WatershedResult:
    """Apply distance-transform marker creation and OpenCV watershed to split touching fruits."""
    if bgr_image is None or bgr_image.size == 0 or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Watershed requires a non-empty 3-channel BGR image.")
    if binary_mask is None or binary_mask.size == 0 or binary_mask.ndim != 2:
        raise ValueError("Watershed requires a non-empty 2D binary mask.")
    if bgr_image.shape[:2] != binary_mask.shape[:2]:
        raise ValueError(
            f"Image shape {bgr_image.shape[:2]} does not match mask shape {binary_mask.shape[:2]}."
        )

    bin_u8 = np.where(binary_mask > 0, 255, 0).astype(np.uint8)
    auto_min, auto_max = compute_area_bounds(bin_u8.shape)
    eff_min = auto_min if min_area is None else float(min_area)
    eff_max = auto_max if max_area is None else float(max_area)

    if not np.any(bin_u8 > 0):
        empty_f = np.zeros(bin_u8.shape, dtype=np.float32)
        empty_i = np.ones(bin_u8.shape, dtype=np.int32)
        return WatershedResult(
            source_mask=source_mask,
            distance_map=empty_f,
            sure_fg=bin_u8.copy(),
            sure_bg=bin_u8.copy(),
            unknown=bin_u8.copy(),
            markers_initial=empty_i,
            markers_watershed=empty_i.copy(),
            candidates=[],
            raw_region_count=0,
            peak_centers=[],
        )

    filled_u8 = fill_small_interior_holes(bin_u8)
    distance_map = compute_distance_transform(filled_u8)
    sure_fg, peak_centers = find_fruit_center_markers(
        filled_u8,
        distance_map,
        min_component_area=eff_min,
        rel_dist_threshold=rel_dist_threshold,
        min_peak_dist_px=min_peak_dist_px,
        peak_separation_factor=peak_separation_factor,
    )
    sure_fg = cv2.bitwise_and(sure_fg, filled_u8)

    bg_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (WATERSHED_BG_DILATE_KERNEL, WATERSHED_BG_DILATE_KERNEL)
    )
    sure_bg = cv2.dilate(filled_u8, bg_k, iterations=WATERSHED_BG_DILATE_ITERATIONS)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_markers, markers = cv2.connectedComponents((sure_fg > 0).astype(np.uint8))
    # Shift labels by +1 so background=1 and foreground seeds start at 2; unknown becomes 0.
    markers = markers + 1
    markers[unknown == 255] = 0
    markers_initial = markers.copy()

    if num_markers <= 1:
        return WatershedResult(
            source_mask=source_mask,
            distance_map=distance_map,
            sure_fg=sure_fg,
            sure_bg=sure_bg,
            unknown=unknown,
            markers_initial=markers_initial,
            markers_watershed=markers_initial.copy(),
            candidates=[],
            raw_region_count=0,
            peak_centers=peak_centers,
        )

    # Mask out background pixels to (0, 0, 0) so the foreground/background boundary forms
    # a strong gradient wall and background label=1 cannot flood inward across specular highlights.
    masked_bgr = cv2.bitwise_and(bgr_image, bgr_image, mask=filled_u8)
    ws_markers = cv2.watershed(masked_bgr, markers.astype(np.int32))

    # Extract individual region candidates while explicitly excluding boundary (-1) and bg (1).
    region_entries: list[tuple[tuple[int, int, int, int], np.ndarray, float, float]] = []
    raw_regions = 0
    for label_id in range(2, num_markers + 1):
        # Constrain region to original cleaned mask pixels to prevent dilation spillover.
        region_mask = np.where((ws_markers == label_id) & (bin_u8 > 0), 255, 0).astype(np.uint8)
        pixel_area = float(np.count_nonzero(region_mask))
        if pixel_area == 0.0:
            continue
        raw_regions += 1
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        if pixel_area < eff_min or pixel_area > eff_max:
            continue
        perimeter = float(cv2.arcLength(largest, closed=True))
        bbox = cv2.boundingRect(region_mask)
        region_entries.append((bbox, largest, pixel_area, perimeter))

    region_entries.sort(key=lambda item: (item[0][1], item[0][0]))

    candidates: list[CandidateRegion] = []
    next_id = start_id
    for bbox, contour, area, perimeter in region_entries:
        moments = cv2.moments(contour)
        if moments["m00"] > 1e-6:
            centroid = (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))
        else:
            x, y, w, h = bbox
            centroid = (float(x + w / 2.0), float(y + h / 2.0))
        circularity = float((4.0 * math.pi * area) / (perimeter * perimeter)) if perimeter > 1e-6 else 0.0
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

    return WatershedResult(
        source_mask=source_mask,
        distance_map=distance_map,
        sure_fg=sure_fg,
        sure_bg=sure_bg,
        unknown=unknown,
        markers_initial=markers_initial,
        markers_watershed=ws_markers,
        candidates=candidates,
        raw_region_count=raw_regions,
        peak_centers=peak_centers,
    )


def segment_watershed_candidates(
    preprocessed: PreprocessedImage,
    cleaned_masks: CleanedSegmentationMasks,
    include_combined: bool = False,
) -> tuple[list[CandidateRegion], dict[str, WatershedResult]]:
    """Run watershed separately on apple and orange masks (and optionally combined mask)."""
    apple_res = run_watershed_on_mask(
        preprocessed.blurred_bgr,
        cleaned_masks.apple_mask,
        source_mask="apple_mask",
        start_id=1,
    )
    orange_res = run_watershed_on_mask(
        preprocessed.blurred_bgr,
        cleaned_masks.orange_mask,
        source_mask="orange_mask",
        start_id=len(apple_res.candidates) + 1,
    )

    results: dict[str, WatershedResult] = {
        "apple_mask": apple_res,
        "orange_mask": orange_res,
    }
    if include_combined:
        results["combined_mask"] = run_watershed_on_mask(
            preprocessed.blurred_bgr,
            cleaned_masks.combined_mask,
            source_mask="combined_mask",
            start_id=1,
        )

    return apple_res.candidates + orange_res.candidates, results


def _region_palette(count: int) -> list[tuple[int, int, int]]:
    """Generate distinct deterministic BGR colours for watershed regions."""
    colors: list[tuple[int, int, int]] = []
    for idx in range(max(1, count)):
        hue = int((idx * 37) % 180)
        hsv = np.array([[[hue, 220, 235]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return colors


def save_watershed_debug_visualizations(
    bgr_image: np.ndarray,
    result: WatershedResult,
    stem: str,
    output_dir: str | Path = WATERSHED_INTERMEDIATE_DIR,
) -> dict[str, Path]:
    """Save separate debug images for markers, watershed boundaries, and final regions."""
    out_dir = Path(output_dir)
    tag = result.source_mask.replace("_mask", "")

    # 1. Markers visualization over normalized distance transform
    dist_norm = cv2.normalize(result.distance_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    markers_vis = cv2.applyColorMap(dist_norm, cv2.COLORMAP_INFERNO)
    markers_vis[result.unknown == 255] = (
        0.7 * markers_vis[result.unknown == 255] + 0.3 * np.array([255, 255, 0])
    ).astype(np.uint8)
    markers_vis[result.sure_fg == 255] = (0, 255, 0)
    for px, py, _ in result.peak_centers:
        cv2.circle(markers_vis, (px, py), 3, (0, 0, 255), -1)
    cv2.putText(
        markers_vis,
        f"{result.source_mask}: seeds={len(result.peak_centers)}",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # 2. Watershed boundaries visualization on original BGR
    boundaries_vis = bgr_image.copy()
    boundary_mask = cv2.dilate(
        (result.markers_watershed == -1).astype(np.uint8) * 255,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    boundaries_vis[boundary_mask > 0] = (255, 0, 255)
    cv2.putText(
        boundaries_vis,
        f"{result.source_mask}: watershed boundaries",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 255),
        2,
        cv2.LINE_AA,
    )

    # 3. Final separated regions visualization
    regions_vis = bgr_image.copy()
    palette = _region_palette(len(result.candidates))
    tint = regions_vis.copy()
    for idx, cand in enumerate(result.candidates):
        col = palette[idx]
        cv2.drawContours(tint, [cand.contour], -1, col, -1)
    regions_vis = cv2.addWeighted(regions_vis, 0.55, tint, 0.45, 0.0)
    for idx, cand in enumerate(result.candidates):
        col = palette[idx]
        cv2.drawContours(regions_vis, [cand.contour], -1, col, 2)
        x, y, w, h = cand.bbox
        cv2.rectangle(regions_vis, (x, y), (x + w, y + h), col, 2)
        cv2.putText(
            regions_vis,
            f"#{cand.candidate_id}",
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    summary_vis = cv2.hconcat([markers_vis, boundaries_vis, regions_vis])
    return {
        "markers": save_image(out_dir / f"{stem}_{tag}_01_markers.png", markers_vis),
        "boundaries": save_image(out_dir / f"{stem}_{tag}_02_boundaries.png", boundaries_vis),
        "regions": save_image(out_dir / f"{stem}_{tag}_03_regions.png", regions_vis),
        "summary": save_image(out_dir / f"{stem}_{tag}_04_summary.png", summary_vis),
    }
