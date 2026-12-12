"""Virtual counting line with directional crossing detection and track-ID deduplication."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from src.tracker import Track


@dataclass(frozen=True)
class CrossingEvent:
    """Recorded line-crossing event for a tracked object."""

    track_id: int
    class_name: str
    frame_idx: int
    timestamp_s: float
    position_xy: tuple[float, float]


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if closed segment p1-p2 intersects segment q1-q2."""
    def cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) - 1e-6 <= c[0] <= max(a[0], b[0]) + 1e-6
            and min(a[1], b[1]) - 1e-6 <= c[1] <= max(a[1], b[1]) + 1e-6
        )

    d1 = cross(q1, q2, p1)
    d2 = cross(q1, q2, p2)
    d3 = cross(p1, p2, q1)
    d4 = cross(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    if abs(d1) < 1e-6 and on_segment(q1, q2, p1):
        return True
    if abs(d2) < 1e-6 and on_segment(q1, q2, p2):
        return True
    if abs(d3) < 1e-6 and on_segment(p1, p2, q1):
        return True
    if abs(d4) < 1e-6 and on_segment(p1, p2, q2):
        return True
    return False


class ObjectCounter:
    """Counts unique tracked objects crossing a configurable virtual line."""

    def __init__(
        self,
        line_start: tuple[float, float],
        line_end: tuple[float, float],
        direction: str = "up",
        min_track_hits: int = 1,
        min_crossing_gap_s: float = 0.0,
    ) -> None:
        self.line_start = (float(line_start[0]), float(line_start[1]))
        self.line_end = (float(line_end[0]), float(line_end[1]))
        self.direction = direction.lower()
        if self.direction not in {"up", "down", "left", "right", "both"}:
            raise ValueError(f"Unsupported counting direction: {direction}")

        self.min_track_hits = int(min_track_hits)
        self.min_crossing_gap_s = float(min_crossing_gap_s)
        self.counted_ids: set[int] = set()
        self.per_class_counts: Counter[str] = Counter()
        self.events: list[CrossingEvent] = []
        self._last_positions: dict[int, tuple[float, float]] = {}
        self._last_event_ts: float | None = None

    @property
    def total_count(self) -> int:
        return len(self.counted_ids)

    def _matches_direction(self, prev_xy: tuple[float, float], curr_xy: tuple[float, float]) -> bool:
        dx = curr_xy[0] - prev_xy[0]
        dy = curr_xy[1] - prev_xy[1]
        if self.direction == "both":
            return True
        if self.direction == "up":
            return dy < 0.0
        if self.direction == "down":
            return dy > 0.0
        if self.direction == "left":
            return dx < 0.0
        if self.direction == "right":
            return dx > 0.0
        return False

    def update(self, tracks: list[Track], frame_idx: int, timestamp_s: float) -> list[CrossingEvent]:
        """Process active tracks for one frame and return newly triggered crossing events."""
        new_events: list[CrossingEvent] = []
        for trk in tracks:
            curr_xy = trk.center_xy
            prev_xy = self._last_positions.get(trk.track_id)
            self._last_positions[trk.track_id] = curr_xy

            if prev_xy is None or trk.track_id in self.counted_ids:
                continue
            if trk.hits < self.min_track_hits:
                continue

            if _segments_intersect(prev_xy, curr_xy, self.line_start, self.line_end):
                if self._matches_direction(prev_xy, curr_xy):
                    if (
                        self._last_event_ts is not None
                        and self.min_crossing_gap_s > 0.0
                        and (timestamp_s - self._last_event_ts) < self.min_crossing_gap_s
                    ):
                        continue
                    self.counted_ids.add(trk.track_id)
                    self.per_class_counts[trk.class_name] += 1
                    self._last_event_ts = timestamp_s
                    evt = CrossingEvent(
                        track_id=trk.track_id,
                        class_name=trk.class_name,
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        position_xy=curr_xy,
                    )
                    self.events.append(evt)
                    new_events.append(evt)
        return new_events
