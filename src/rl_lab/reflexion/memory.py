"""Bounded, de-duplicated episodic memory of verbal lessons (Reflexion, Shinn et al. 2023)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "to",
        "of",
        "and",
        "or",
        "is",
        "are",
        "be",
        "it",
        "its",
        "this",
        "that",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "as",
        "from",
        "when",
        "then",
        "should",
        "must",
        "agent",
        "teacher",
    ]
)


def tokens(text: str) -> frozenset[str]:
    words = re.findall(r"<[a-z ]+>|[a-z]+", text.lower())
    return frozenset(w for w in words if w not in STOPWORDS)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass
class Lesson:
    text: str
    added_at: int
    confirmed_at: int
    confirmations: int = 1


class LessonMemory:
    """At most ``capacity`` lessons; near-duplicates refresh recency instead of being added.

    ``version`` changes only when the stored set of lessons changes, so the planner's
    per-situation plan table is invalidated only by real memory updates.
    """

    def __init__(self, capacity: int, similarity: float) -> None:
        self.capacity = capacity
        self.similarity = similarity
        self.items: list[Lesson] = []
        self.version = 0
        self.tick = 0

    def add(self, text: str) -> str:
        """Insert a lesson. Returns ``duplicate``, ``added`` or ``evicted``."""
        self.tick += 1
        new = tokens(text)
        best, best_sim = None, -1.0
        for item in self.items:
            sim = jaccard(new, tokens(item.text))
            if sim > best_sim:
                best, best_sim = item, sim
        if best is not None and best_sim >= self.similarity:
            best.confirmed_at = self.tick
            best.confirmations += 1
            return "duplicate"
        outcome = "added"
        if len(self.items) >= self.capacity:
            oldest = min(self.items, key=lambda i: (i.confirmed_at, i.added_at))
            self.items.remove(oldest)
            outcome = "evicted"
        self.items.append(Lesson(text.strip(), self.tick, self.tick))
        self.version += 1
        return outcome

    def lessons(self) -> list[str]:
        return [i.text for i in self.items]

    def state_dict(self) -> dict[str, Any]:
        return {
            "items": [i.__dict__.copy() for i in self.items],
            "version": self.version,
            "tick": self.tick,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.items = [Lesson(**d) for d in state["items"]]
        self.version = int(state["version"])
        self.tick = int(state["tick"])
