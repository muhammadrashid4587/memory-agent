"""Importance scoring for memory entries with decay functions."""

from __future__ import annotations

import math
import time
import logging
from typing import Any

from memory_agent.core.memory import MemoryEntry

logger = logging.getLogger(__name__)


class ImportanceScorer:
    """Rate memory importance based on multiple signals."""

    def __init__(
        self,
        recency_weight: float = 0.3,
        frequency_weight: float = 0.2,
        relevance_weight: float = 0.3,
        salience_weight: float = 0.2,
        decay_half_life_hours: float = 168.0,  # 1 week
    ):
        self.recency_weight = recency_weight
        self.frequency_weight = frequency_weight
        self.relevance_weight = relevance_weight
        self.salience_weight = salience_weight
        self.decay_half_life_hours = decay_half_life_hours

    def score(self, entry: MemoryEntry, context: str = "") -> float:
        """Calculate overall importance score for a memory entry."""
        recency = self._recency_score(entry)
        frequency = self._frequency_score(entry)
        relevance = self._relevance_score(entry, context)
        salience = self._salience_score(entry)

        score = (
            self.recency_weight * recency
            + self.frequency_weight * frequency
            + self.relevance_weight * relevance
            + self.salience_weight * salience
        )
        return max(0.0, min(1.0, score))

    def score_batch(self, entries: list[MemoryEntry], context: str = "") -> list[tuple[MemoryEntry, float]]:
        """Score multiple entries and return sorted by importance."""
        scored = [(entry, self.score(entry, context)) for entry in entries]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def apply_decay(self, entries: list[MemoryEntry]) -> None:
        """Apply time-based decay to importance scores."""
        for entry in entries:
            decay = self._exponential_decay(entry)
            entry.importance *= decay

    def _recency_score(self, entry: MemoryEntry) -> float:
        """Score based on how recently the memory was accessed."""
        age_hours = (time.time() - entry.last_accessed) / 3600
        return self._exponential_decay_value(age_hours, self.decay_half_life_hours)

    def _frequency_score(self, entry: MemoryEntry) -> float:
        """Score based on access frequency."""
        # Logarithmic scaling: diminishing returns after many accesses
        return min(1.0, math.log1p(entry.access_count) / math.log1p(20))

    def _relevance_score(self, entry: MemoryEntry, context: str) -> float:
        """Score based on relevance to current context."""
        if not context:
            return 0.5  # Neutral when no context
        context_words = set(context.lower().split())
        memory_words = set(entry.content.lower().split())
        if not context_words:
            return 0.5
        overlap = len(context_words & memory_words) / len(context_words)
        return min(1.0, overlap * 2)  # Boost small overlaps

    def _salience_score(self, entry: MemoryEntry) -> float:
        """Score based on emotional/informational salience markers."""
        salience = 0.5  # Base salience
        content_lower = entry.content.lower()

        # Salience boosters
        high_salience_markers = ["important", "critical", "remember", "always", "never", "key", "crucial", "must"]
        for marker in high_salience_markers:
            if marker in content_lower:
                salience += 0.1

        # Tags boost
        priority_tags = {"important", "preference", "fact", "decision", "instruction"}
        if set(entry.tags) & priority_tags:
            salience += 0.15

        return min(1.0, salience)

    def _exponential_decay(self, entry: MemoryEntry) -> float:
        """Calculate decay factor for an entry."""
        age_hours = (time.time() - entry.last_accessed) / 3600
        return self._exponential_decay_value(age_hours, self.decay_half_life_hours)

    @staticmethod
    def _exponential_decay_value(age: float, half_life: float) -> float:
        """Exponential decay: value halves every half_life units."""
        if half_life <= 0:
            return 0.0
        return math.exp(-0.693 * age / half_life)
