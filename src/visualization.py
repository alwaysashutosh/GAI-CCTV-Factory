"""OpenCV rendering utilities for conveyor monitoring overlays and annotated video export."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from src.belt_speed import BeltSpeedEstimate
from src.object_counter import ObjectCounter
from src.object_speed import ObjectSpeedEstimate
from src.preprocessing import render_roi_overlay
from src.tracker import Track

_PALETTE = [
    (0, 220, 255),
    (80, 255, 120),
    (255, 180, 50),
    (255, 100, 180),
    (180, 120, 255),
    (80, 180, 255),
]


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[track_id % len(_PALETTE)]


def draw_pipeline_overlay(
    frame: np.ndarray,
    roi_polygon_px: np.ndarray,
    line_start: tuple[float, float],
    line_end: tuple[float, float],
    tracks: Sequence[Track],
    counter: ObjectCounter,
    object_speeds: dict[int, ObjectSpeedEstimate],
    belt_estimate: BeltSpeedEstimate,
    processing_fps: float,
    latency_ms: float,
    timestamp_s: float,
) -> np.ndarray:
    """Render ROI, counting line, tracked objects, speeds, belt status, and telemetry HUD."""
    vis = render_roi_overlay(frame, roi_polygon_px, alpha=0.10, color=(0, 200, 100))

    # Virtual counting line
    p1 = (int(round(line_start[0])), int(round(line_start[1])))
    p2 = (int(round(line_end[0])), int(round(line_end[1])))
    cv2.line(vis, p1, p2, (0, 60, 255), 3, cv2.LINE_AA)
    cv2.putText(vis, "COUNT LINE", (p2[0] + 8, p2[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 60, 255), 2)

    # Tracked bounding boxes, trails, IDs, and individual speeds
    for trk in tracks:
        color = _color_for_id(trk.track_id)
        x1, y1, x2, y2 = [int(round(v)) for v in trk.xyxy]
        cx, cy = [int(round(v)) for v in trk.center_xy]

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.circle(vis, (cx, cy), 4, color, -1)

        if len(trk.history) >= 2:
            trail_pts = np.array(
                [[int(round(obs.center_xy[0])), int(round(obs.center_xy[1]))] for obs in trk.history],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(vis, [trail_pts], False, color, 2, cv2.LINE_AA)

        spd = object_speeds.get(trk.track_id)
        if spd is not None and spd.valid and spd.speed is not None:
            tag = "cal" if spd.is_calibrated else "uncal"
            spd_txt = f" | {spd.speed:.2f} {spd.unit} ({tag})"
        else:
            spd_txt = ""

        label = f"ID {trk.track_id} {trk.class_name}{spd_txt}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(vis, label, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 2)

    # Telemetry HUD panel (top-right / top-left)
    panel_w = min(vis.shape[1] - 16, 460)
    panel_h = 135
    overlay = vis.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, dst=vis)

    belt_spd_str = (
        f"{belt_estimate.speed:.2f} {belt_estimate.unit}"
        if belt_estimate.speed is not None
        else "N/A"
    )
    belt_cal_tag = "CALIBRATED" if belt_estimate.is_calibrated else "UNCALIBRATED"
    state_color = {
        "RUNNING": (80, 255, 120),
        "STOPPED": (80, 180, 255),
        "SLOWING": (0, 200, 255),
        "LOW_CONFIDENCE": (0, 100, 255),
        "UNAVAILABLE": (160, 160, 160),
    }.get(belt_estimate.state, (255, 255, 255))

    lines = [
        (f"Time: {timestamp_s:.2f}s | FPS: {processing_fps:.1f} ({latency_ms:.0f} ms)", (240, 240, 240)),
        (f"Total Count: {counter.total_count} | Active Tracks: {len(tracks)}", (0, 255, 255)),
        (f"Belt: {belt_spd_str} [{belt_estimate.state}] ({belt_cal_tag})", state_color),
        (f"Belt Conf: {belt_estimate.confidence:.2f} | Feats: {belt_estimate.tracked_features} | Inliers: {belt_estimate.inlier_ratio:.2f}", (200, 210, 220)),
    ]
    y_cursor = 32
    for text, clr in lines:
        cv2.putText(vis, text, (18, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.54, clr, 2, cv2.LINE_AA)
        y_cursor += 28

    return vis
