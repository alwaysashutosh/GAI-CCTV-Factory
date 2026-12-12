"""Unit tests for virtual line object counter and duplicate prevention."""

from __future__ import annotations

from collections import deque

from src.object_counter import ObjectCounter
from src.tracker import Track


def _trk(track_id: int, cx: float, cy: float, cls_name: str = "jar") -> Track:
    return Track(
        track_id=track_id,
        xyxy=(cx - 20, cy - 20, cx + 20, cy + 20),
        center_xy=(cx, cy),
        contact_xy=(cx, cy + 20),
        confidence=0.9,
        class_id=0,
        class_name=cls_name,
        age=5,
        hits=5,
        time_since_update=0,
        history=deque(),
    )


def test_object_counter_directional_and_deduplication():
    counter = ObjectCounter(line_start=(100, 300), line_end=(300, 300), direction="up")

    # Track 1 moves upward across y=300
    assert counter.update([_trk(1, 200, 330, "jar")], 0, 0.0) == []
    evts = counter.update([_trk(1, 200, 280, "jar")], 1, 0.1)
    assert len(evts) == 1
    assert counter.total_count == 1
    assert counter.per_class_counts["jar"] == 1

    # Track 1 jittering back down and up again must NOT double-count
    counter.update([_trk(1, 200, 310, "jar")], 2, 0.2)
    counter.update([_trk(1, 200, 270, "jar")], 3, 0.3)
    assert counter.total_count == 1

    # Track 2 moving downward (wrong direction) must NOT be counted
    counter.update([_trk(2, 220, 260, "box")], 4, 0.4)
    counter.update([_trk(2, 220, 340, "box")], 5, 0.5)
    assert counter.total_count == 1

    # Track 3 moving upward across line -> counted
    counter.update([_trk(3, 180, 310, "box")], 6, 0.6)
    evts3 = counter.update([_trk(3, 180, 290, "box")], 7, 0.7)
    assert len(evts3) == 1
    assert counter.total_count == 2
    assert counter.per_class_counts == {"jar": 1, "box": 1}
