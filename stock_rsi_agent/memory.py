from __future__ import annotations

from typing import Dict, List, Tuple

from .types import MemoryLesson


class StrategyMemory:
    """Persistent regime-indexed lesson store with forgetting decay."""

    def __init__(self, decay: float = 0.92, max_lessons: int = 24) -> None:
        self.decay = decay
        self.max_lessons = max_lessons
        self.lessons: List[MemoryLesson] = []

    def add_lesson(self, lesson: MemoryLesson) -> None:
        # Decay existing lessons so stale regimes fade smoothly.
        for existing in self.lessons:
            existing.weight *= self.decay
        self.lessons.append(lesson)
        self.lessons.sort(key=lambda x: x.weight, reverse=True)
        if len(self.lessons) > self.max_lessons:
            self.lessons = self.lessons[: self.max_lessons]

    def query(self, regime: str) -> Tuple[float, List[str]]:
        """Return bounded score adjustment and human-readable lesson hints for a regime."""
        total_adj = 0.0
        hints: List[str] = []
        for item in self.lessons:
            if item.regime == regime or item.regime == "all":
                total_adj += item.score_adjustment * item.weight
                hints.append(f"[{item.cause}] {item.summary}")
        bounded = max(-0.25, min(0.25, total_adj))
        return bounded, hints[:3]

    def cause_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in self.lessons:
            counts[item.cause] = counts.get(item.cause, 0) + 1
        return counts
