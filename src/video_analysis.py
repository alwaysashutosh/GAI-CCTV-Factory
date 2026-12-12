"""Video inspection and contact-sheet generation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.preprocessing import build_contact_sheet, resize_frame
from src.video_input import read_video_metadata


def inspect_video(
    video_path: str | Path,
    frames_output_dir: str | Path | None = None,
    contact_sheet_path: str | Path | None = None,
    n_samples: int = 9,
) -> dict[str, Any]:
    """Inspect metadata, sample representative frames, and optionally save a contact sheet."""
    path = Path(video_path)
    meta = read_video_metadata(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")

    indices = np.linspace(0, max(meta.frame_count - 1, 0), n_samples, dtype=int)
    labeled_frames: list[tuple[np.ndarray, str]] = []
    sample_records: list[dict[str, Any]] = []

    if frames_output_dir is not None:
        out_dir = Path(frames_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = None

    try:
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            ts_s = pos_ms / 1000.0 if pos_ms > 0 else (frame_idx / meta.fps if meta.fps > 0 else 0.0)
            label = f"#{int(frame_idx)} ({ts_s:.2f}s)"
            labeled_frames.append((frame, label))

            saved_path = None
            if out_dir is not None:
                saved_path = out_dir / f"frame_{int(frame_idx):05d}.jpg"
                cv2.imwrite(str(saved_path), frame)

            sample_records.append(
                {
                    "frame_idx": int(frame_idx),
                    "timestamp_s": round(ts_s, 3),
                    "path": str(saved_path) if saved_path else None,
                }
            )
    finally:
        cap.release()

    sheet_out = None
    if contact_sheet_path is not None and labeled_frames:
        sheet_out = str(build_contact_sheet(labeled_frames, contact_sheet_path))

    return {
        "file": path.name,
        "width": meta.width,
        "height": meta.height,
        "fps": round(meta.fps, 3),
        "frame_count": meta.frame_count,
        "duration_s": round(meta.duration_s, 2),
        "fourcc": meta.fourcc,
        "contact_sheet": sheet_out,
        "samples": sample_records,
    }
