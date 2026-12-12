"""Frame preprocessing, ROI masking, frame extraction, and camera stabilization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from src.video_input import FramePacket, VideoReader


def resize_frame(frame: np.ndarray, target_width: int | None) -> np.ndarray:
    """Resize *frame* preserving aspect ratio when *target_width* is provided."""
    if target_width is None or target_width <= 0 or frame.shape[1] == target_width:
        return frame
    scale = target_width / float(frame.shape[1])
    target_height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def resolve_roi_polygon(
    roi_polygon_norm: Sequence[Sequence[float]],
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Convert normalized [x, y] polygon coordinates in [0, 1] to integer pixel coordinates."""
    pts = [
        [int(round(pt[0] * frame_width)), int(round(pt[1] * frame_height))]
        for pt in roi_polygon_norm
    ]
    return np.asarray(pts, dtype=np.int32)


def build_roi_mask(frame_shape: tuple[int, ...], roi_polygon_px: np.ndarray) -> np.ndarray:
    """Return a binary uint8 mask (255 inside ROI polygon, 0 outside)."""
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(roi_polygon_px) >= 3:
        cv2.fillPoly(mask, [roi_polygon_px.reshape((-1, 1, 2))], 255)
    else:
        mask[:, :] = 255
    return mask


def point_in_roi(x: float, y: float, roi_polygon_px: np.ndarray) -> bool:
    """Check whether image point (x, y) lies inside or on the ROI polygon."""
    if len(roi_polygon_px) < 3:
        return True
    return cv2.pointPolygonTest(roi_polygon_px.reshape((-1, 1, 2)), (float(x), float(y)), False) >= 0


def render_roi_overlay(
    frame: np.ndarray,
    roi_polygon_px: np.ndarray,
    alpha: float = 0.22,
    color: tuple[int, int, int] = (0, 220, 120),
) -> np.ndarray:
    """Draw a semi-transparent ROI polygon overlay for visual inspection."""
    vis = frame.copy()
    if len(roi_polygon_px) >= 3:
        fill = vis.copy()
        cv2.fillPoly(fill, [roi_polygon_px.reshape((-1, 1, 2))], color)
        cv2.addWeighted(fill, alpha, vis, 1.0 - alpha, 0.0, dst=vis)
        cv2.polylines(vis, [roi_polygon_px.reshape((-1, 1, 2))], True, color, 2, cv2.LINE_AA)
        for i, (px, py) in enumerate(roi_polygon_px):
            cv2.circle(vis, (int(px), int(py)), 5, (0, 255, 255), -1)
            cv2.putText(vis, f"P{i}", (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return vis


@dataclass
class CameraMotionEstimate:
    """Estimated inter-frame camera ego-motion measured on static background."""

    shift_px: float
    dx_px: float
    dy_px: float
    is_stable: bool
    tracked_features: int


class BackgroundCameraMonitor:
    """Tracks static background features outside the conveyor ROI to measure camera stability."""

    def __init__(self, roi_mask: np.ndarray, max_shift_px: float = 3.0) -> None:
        self.bg_mask = cv2.bitwise_not(roi_mask)
        self.max_shift_px = max_shift_px
        self._prev_gray: np.ndarray | None = None

    def update(self, gray: np.ndarray) -> CameraMotionEstimate:
        """Estimate camera shift relative to the previous frame."""
        if self._prev_gray is None:
            self._prev_gray = gray
            return CameraMotionEstimate(0.0, 0.0, 0.0, True, 0)

        pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=80,
            qualityLevel=0.05,
            minDistance=15,
            mask=self.bg_mask,
        )
        if pts is None or len(pts) < 6:
            self._prev_gray = gray
            return CameraMotionEstimate(0.0, 0.0, 0.0, True, 0)

        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts, None)
        self._prev_gray = gray
        if nxt is None or status is None:
            return CameraMotionEstimate(0.0, 0.0, 0.0, True, 0)

        valid = status.flatten() == 1
        good_prev = pts[valid].reshape(-1, 2)
        good_nxt = nxt[valid].reshape(-1, 2)
        if len(good_prev) < 4:
            return CameraMotionEstimate(0.0, 0.0, 0.0, True, len(good_prev))

        deltas = good_nxt - good_prev
        dx = float(np.median(deltas[:, 0]))
        dy = float(np.median(deltas[:, 1]))
        shift = float(np.hypot(dx, dy))
        return CameraMotionEstimate(
            shift_px=shift,
            dx_px=dx,
            dy_px=dy,
            is_stable=shift <= self.max_shift_px,
            tracked_features=len(good_prev),
        )


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    interval_frames: int = 15,
    resize_width: int | None = None,
    max_frames: int | None = None,
) -> list[dict]:
    """Extract frames at *interval_frames* preserving frame number and timestamp."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    with VideoReader(video_path, sample_interval=interval_frames, max_frames=max_frames) as reader:
        for pkt in reader:
            img = resize_frame(pkt.image, resize_width)
            fname = f"frame_{pkt.frame_idx:05d}.jpg"
            fpath = out_dir / fname
            cv2.imwrite(str(fpath), img)
            records.append(
                {
                    "frame_idx": pkt.frame_idx,
                    "timestamp_s": round(pkt.timestamp_s, 4),
                    "path": str(fpath),
                    "width": img.shape[1],
                    "height": img.shape[0],
                }
            )
    return records


def build_contact_sheet(
    frames_with_labels: Sequence[tuple[np.ndarray, str]],
    output_path: str | Path,
    cols: int = 3,
    thumb_width: int = 480,
) -> Path:
    """Assemble labeled thumbnails into a grid contact sheet image."""
    if not frames_with_labels:
        raise ValueError("Cannot build contact sheet from empty frame list.")

    thumbs: list[np.ndarray] = []
    for frame, label in frames_with_labels:
        thumb = resize_frame(frame, thumb_width)
        cv2.rectangle(thumb, (4, 4), (min(thumb.shape[1] - 4, 240), 32), (0, 0, 0), -1)
        cv2.putText(thumb, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        thumbs.append(thumb)

    th, tw = thumbs[0].shape[:2]
    rows = (len(thumbs) + cols - 1) // cols
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, thumb in enumerate(thumbs):
        r, c = divmod(idx, cols)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = thumb

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path
