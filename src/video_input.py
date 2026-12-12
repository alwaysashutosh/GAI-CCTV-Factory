"""Streaming video input utilities that read frames without loading whole videos into RAM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Basic video stream metadata."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    fourcc: str


@dataclass
class FramePacket:
    """Single decoded video frame with frame index and timestamp."""

    frame_idx: int
    timestamp_s: float
    image: np.ndarray


def decode_fourcc(fourcc_int: int) -> str:
    """Convert OpenCV integer FOURCC code into a 4-character string."""
    return "".join(chr((int(fourcc_int) >> (8 * i)) & 0xFF) for i in range(4))


def read_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect metadata of *video_path* without decoding all frames."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = frame_count / fps if fps > 0 else 0.0
        fourcc = decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))
        return VideoMetadata(
            path=path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_s=duration_s,
            fourcc=fourcc,
        )
    finally:
        cap.release()


class VideoReader:
    """Context-managed, frame-by-frame streaming video reader."""

    def __init__(
        self,
        video_path: str | Path,
        sample_interval: int = 1,
        max_frames: int | None = None,
    ) -> None:
        if sample_interval < 1:
            raise ValueError("sample_interval must be >= 1")
        self.path = Path(video_path)
        self.sample_interval = sample_interval
        self.max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None
        self.metadata = read_video_metadata(self.path)

    def __enter__(self) -> VideoReader:
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {self.path}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[FramePacket]:
        if self._cap is None:
            raise RuntimeError("VideoReader must be used inside a 'with' block.")

        fps = self.metadata.fps
        frame_idx = 0
        yielded = 0
        prev_ts = -1.0

        while True:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                break

            if frame_idx % self.sample_interval == 0:
                pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
                if pos_msec > 0.0:
                    ts_s = pos_msec / 1000.0
                elif fps > 0.0:
                    ts_s = frame_idx / fps
                else:
                    ts_s = float(frame_idx)

                # Guard against duplicate/non-monotonic container timestamps
                if ts_s <= prev_ts and fps > 0.0:
                    ts_s = max(prev_ts + (self.sample_interval / fps), frame_idx / fps)
                prev_ts = ts_s

                yield FramePacket(frame_idx=frame_idx, timestamp_s=ts_s, image=frame)
                yielded += 1
                if self.max_frames is not None and yielded >= self.max_frames:
                    break

            frame_idx += 1
