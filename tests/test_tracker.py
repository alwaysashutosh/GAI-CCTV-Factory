"""Unit tests for ByteTrack multi-object tracker."""

from __future__ import annotations

from src.detector import Detection
from src.tracker import ByteTrackTracker


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.8, cls_name: str = "bottle") -> Detection:
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return Detection(
        xyxy=(x1, y1, x2, y2),
        confidence=conf,
        class_id=0,
        class_name=cls_name,
        center_xy=(cx, cy),
        contact_xy=(cx, y2),
    )


def test_tracker_maintains_id_across_frames_and_low_conf_recovery():
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5, track_buffer=5)

    # Frame 0: high-confidence detection spawns ID 1
    t0 = tracker.update([_det(100, 500, 180, 580, conf=0.85)], frame_idx=0, timestamp_s=0.0)
    assert len(t0) == 1
    tid = t0[0].track_id

    # Frame 1: moves up with high conf -> same ID
    t1 = tracker.update([_det(100, 480, 180, 560, conf=0.80)], frame_idx=1, timestamp_s=0.033)
    assert len(t1) == 1 and t1[0].track_id == tid

    # Frame 2: low-confidence detection (0.20) -> ByteTrack stage-2 recovers same ID
    t2 = tracker.update([_det(100, 460, 180, 540, conf=0.20)], frame_idx=2, timestamp_s=0.066)
    assert len(t2) == 1 and t2[0].track_id == tid
    assert len(t2[0].history) == 3

    # Frame 3: completely missed detection -> no active output this frame, kept in buffer
    t3 = tracker.update([], frame_idx=3, timestamp_s=0.100)
    assert len(t3) == 0

    # Frame 4: reappears near predicted position -> same ID preserved
    t4 = tracker.update([_det(100, 420, 180, 500, conf=0.80)], frame_idx=4, timestamp_s=0.133)
    assert len(t4) == 1 and t4[0].track_id == tid
    assert len(t4[0].history) == 4
