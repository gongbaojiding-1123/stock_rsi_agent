from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from .types import OpenWorldEvent


def _parse_date(date_str: str) -> datetime:
    return datetime.strptime(date_str[:10], "%Y-%m-%d")


class OpenWorldFeed:
    """Timestamped open-world event store enforcing zero look-ahead bias."""

    def __init__(self, events: List[OpenWorldEvent]) -> None:
        self.events = sorted(events, key=lambda e: e.date)

    @classmethod
    def from_json(cls, path: str | Path) -> "OpenWorldFeed":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        events = [
            OpenWorldEvent(
                date=str(item["date"]),
                category=str(item.get("category", "macro")),
                title=str(item.get("title", "")),
                sentiment=float(item.get("sentiment", 0.0)),
                impact=float(item.get("impact", 0.5)),
                source=str(item.get("source", "open_world")),
            )
            for item in raw
        ]
        return cls(events)

    def recent_events(
        self, as_of_date: str, lookback_days: int = 10
    ) -> List[OpenWorldEvent]:
        """Return ONLY events with `event.date <= as_of_date` inside lookback window."""
        cutoff = _parse_date(as_of_date)
        result: List[OpenWorldEvent] = []
        for ev in self.events:
            ev_dt = _parse_date(ev.date)
            if ev_dt > cutoff:
                continue  # strict no-lookahead guard
            age = (cutoff - ev_dt).days
            if 0 <= age <= lookback_days:
                result.append(ev)
        return result

    def aggregate_signal(
        self, as_of_date: str, lookback_days: int = 10
    ) -> Tuple[float, float, List[OpenWorldEvent]]:
        """Compute time-decayed weighted sentiment score in [-1, 1] and shock strength."""
        events = self.recent_events(as_of_date, lookback_days)
        if not events:
            return 0.0, 0.0, []
        cutoff = _parse_date(as_of_date)
        weighted_sum = 0.0
        weight_total = 0.0
        for ev in events:
            age = (cutoff - _parse_date(ev.date)).days
            decay = max(0.2, 1.0 - age / max(1.0, float(lookback_days + 1)))
            w = max(0.05, ev.impact) * decay
            weighted_sum += ev.sentiment * w
            weight_total += w
        score = max(-1.0, min(1.0, weighted_sum / weight_total)) if weight_total else 0.0
        conf = min(1.0, weight_total / 1.2)
        return score, conf, events
