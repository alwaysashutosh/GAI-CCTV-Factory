"""ByteTrack multi-object tracker using Kalman prediction and two-stage SciPy association."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.detector import Detection


@dataclass
class TrackObservation:
    """Single frame observation belonging to a tracked object."""

    frame_idx: int
    timestamp_s: float
    xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    contact_xy: tuple[float, float]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class Track:
    """Active tracked object with bounded observation history."""

    track_id: int
    xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    contact_xy: tuple[float, float]
    confidence: float
    class_id: int
    class_name: str
    age: int
    hits: int
    time_since_update: int
    history: deque[TrackObservation] = field(default_factory=deque)


def _xyxy_to_xyah(xyxy: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    w = max(1e-3, x2 - x1)
    h = max(1e-3, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float64)


def _xyah_to_xyxy(xyah: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, a, h = xyah[:4]
    h = max(1e-3, float(h))
    w = max(1e-3, float(a) * h)
    return (float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h))


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between N×4 and M×4 xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union


class _KalmanBoxTracker:
    """Constant-velocity Kalman filter for bounding boxes in (cx, cy, aspect, height) space."""

    _F = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0

    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(self, det: Detection, track_id: int, frame_idx: int, timestamp_s: float, history_length: int) -> None:
        self.track_id = track_id
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = _xyxy_to_xyah(det.xyxy)

        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4, 1e4])
        self.Q = np.diag([1.0, 1.0, 1e-2, 1.0, 1e-1, 1e-1, 1e-4, 1e-1])
        self.R = np.diag([1.0, 1.0, 10.0, 1.0])

        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.last_det = det
        self.history: deque[TrackObservation] = deque(maxlen=history_length)
        self._append_history(det, frame_idx, timestamp_s)

    def _append_history(self, det: Detection, frame_idx: int, timestamp_s: float) -> None:
        self.history.append(
            TrackObservation(
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                xyxy=det.xyxy,
                center_xy=det.center_xy,
                contact_xy=det.contact_xy,
                confidence=det.confidence,
                class_id=det.class_id,
                class_name=det.class_name,
            )
        )

    def predict(self) -> tuple[float, float, float, float]:
        if self.x[3] + self.x[7] <= 0:
            self.x[7] = 0.0
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return _xyah_to_xyxy(self.x)

    def update(self, det: Detection, frame_idx: int, timestamp_s: float) -> None:
        z = _xyxy_to_xyah(det.xyxy)
        S = self._H @ self.P @ self._H.T + self.R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self._H @ self.x)
        self.P = (np.eye(8) - K @ self._H) @ self.P
        self.hits += 1
        self.time_since_update = 0
        self.last_det = det
        self._append_history(det, frame_idx, timestamp_s)

    def current_xyxy(self) -> tuple[float, float, float, float]:
        return _xyah_to_xyxy(self.x)

    def to_track(self) -> Track:
        xyxy = self.last_det.xyxy if self.time_since_update == 0 else self.current_xyxy()
        cx = 0.5 * (xyxy[0] + xyxy[2])
        cy = 0.5 * (xyxy[1] + xyxy[3])
        return Track(
            track_id=self.track_id,
            xyxy=xyxy,
            center_xy=(cx, cy),
            contact_xy=(cx, xyxy[3]),
            confidence=self.last_det.confidence,
            class_id=self.last_det.class_id,
            class_name=self.last_det.class_name,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
            history=self.history,
        )


def _associate_iou(
    tracks: list[_KalmanBoxTracker],
    dets: list[Detection],
    match_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.asarray([t.current_xyxy() for t in tracks], dtype=np.float64)
    d_boxes = np.asarray([d.xyxy for d in dets], dtype=np.float64)
    iou = _iou_matrix(t_boxes, d_boxes)
    cost = 1.0 - iou

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))

    max_cost = 1.0 - (1.0 - match_thresh) if match_thresh > 0.5 else match_thresh
    # match_thresh in ByteTrack is typically ~0.8 (max IoU cost threshold, i.e. IoU >= 1 - match_thresh = 0.2)
    iou_min = max(0.05, 1.0 - match_thresh)

    for r, c in zip(row_ind, col_ind):
        if iou[r, c] >= iou_min:
            matched.append((int(r), int(c)))
            unmatched_t.discard(int(r))
            unmatched_d.discard(int(c))

    return matched, sorted(unmatched_t), sorted(unmatched_d)


class ByteTrackTracker:
    """Two-stage ByteTrack multi-object tracker."""

    def __init__(
        self,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        history_length: int = 60,
        exit_zone_y: float | None = None,
        exit_coast_frames: int = 2,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.history_length = int(history_length)
        self.exit_zone_y = exit_zone_y
        self.exit_coast_frames = int(exit_coast_frames)

        self._next_id = 1
        self._trackers: list[_KalmanBoxTracker] = []

    def reset(self) -> None:
        self._next_id = 1
        self._trackers.clear()

    def update(
        self,
        detections: list[Detection],
        frame_idx: int,
        timestamp_s: float,
    ) -> list[Track]:
        """Update tracker state for one frame and return currently confirmed/active tracks."""
        for trk in self._trackers:
            trk.predict()

        high_dets = [d for d in detections if d.confidence >= self.track_high_thresh]
        low_dets = [d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh]

        # Stage 1: match all existing trackers against high-confidence detections
        matched_1, unmatched_trk_idx, unmatched_high_idx = _associate_iou(
            self._trackers, high_dets, self.match_thresh
        )
        for t_idx, d_idx in matched_1:
            self._trackers[t_idx].update(high_dets[d_idx], frame_idx, timestamp_s)

        # Stage 2: recover occluded tracks using low-confidence detections (active tracks only)
        rem_active_indices = [
            i for i in unmatched_trk_idx if self._trackers[i].time_since_update <= 2
        ]
        rem_active_trackers = [self._trackers[i] for i in rem_active_indices]
        matched_2, _, _ = _associate_iou(rem_active_trackers, low_dets, match_thresh=0.70)
        for local_t_idx, d_idx in matched_2:
            global_t_idx = rem_active_indices[local_t_idx]
            self._trackers[global_t_idx].update(low_dets[d_idx], frame_idx, timestamp_s)

        # Stage 3: spawn new tracks from unmatched high-confidence detections
        for d_idx in unmatched_high_idx:
            det = high_dets[d_idx]
            if det.confidence >= self.new_track_thresh:
                self._trackers.append(
                    _KalmanBoxTracker(
                        det=det,
                        track_id=self._next_id,
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        history_length=self.history_length,
                    )
                )
                self._next_id += 1

        # Prune expired tracks (retire tracks in exit/drop-off zone quickly so next item doesn't inherit old ID)
        kept_trackers: list[_KalmanBoxTracker] = []
        for t in self._trackers:
            if t.time_since_update > self.track_buffer:
                continue
            if (
                self.exit_zone_y is not None
                and float(t.x[1]) <= self.exit_zone_y
                and t.time_since_update > self.exit_coast_frames
            ):
                continue
            kept_trackers.append(t)
        self._trackers = kept_trackers

        # Return tracks updated in this frame (or very recently active with >=1 hit)
        active_tracks = [
            t.to_track() for t in self._trackers if t.time_since_update == 0
        ]
        return active_tracks
