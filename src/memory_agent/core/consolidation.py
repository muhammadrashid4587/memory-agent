"""Memory consolidation — summarize, compress, and lifecycle management."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic

from memory_agent.core.memory import MemoryEntry, LongTermMemory

logger = logging.getLogger(__name__)


@dataclass
class ConsolidationResult:
    merged_count: int = 0
    pruned_count: int = 0
    summarized_count: int = 0
    new_entries: list[MemoryEntry] = field(default_factory=list)


class MemoryConsolidator:
    """Periodically summarize and compress memories."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        importance_threshold: float = 0.3,
        max_age_days: float = 30.0,
        merge_similarity_threshold: float = 0.8,
    ):
        self.model = model
        self.importance_threshold = importance_threshold
        self.max_age_days = max_age_days
        self.merge_similarity_threshold = merge_similarity_threshold
        self._client = anthropic.AsyncAnthropic()

    async def consolidate(self, memory: LongTermMemory) -> ConsolidationResult:
        """Run a full consolidation pass."""
        result = ConsolidationResult()
        entries = memory.get_all()

        # Phase 1: Prune low-importance old memories
        pruned = self._prune_old(entries, memory)
        result.pruned_count = pruned

        # Phase 2: Merge similar memories
        remaining = memory.get_all()
        merged = await self._merge_similar(remaining, memory)
        result.merged_count = merged

        # Phase 3: Summarize verbose memories
        remaining = memory.get_all()
        summarized = await self._summarize_verbose(remaining, memory)
        result.summarized_count = summarized

        result.new_entries = memory.get_all()
        logger.info(f"Consolidation: pruned={pruned}, merged={merged}, summarized={summarized}")
        return result

    def _prune_old(self, entries: list[MemoryEntry], memory: LongTermMemory) -> int:
        """Remove old, low-importance, rarely-accessed memories."""
        now = time.time()
        max_age_seconds = self.max_age_days * 86400
        pruned = 0

        for entry in entries:
            age = now - entry.created_at
            if age > max_age_seconds and entry.importance < self.importance_threshold and entry.access_count < 3:
                memory.delete(entry.id)
                pruned += 1
        return pruned

    async def _merge_similar(self, entries: list[MemoryEntry], memory: LongTermMemory) -> int:
        """Merge memories with similar content."""
        if len(entries) < 2:
            return 0

        merged = 0
        merged_ids: set[str] = set()

        for i, a in enumerate(entries):
            if a.id in merged_ids:
                continue
            for b in entries[i + 1:]:
                if b.id in merged_ids:
                    continue
                similarity = self._text_similarity(a.content, b.content)
                if similarity >= self.merge_similarity_threshold:
                    # Merge b into a
                    merged_content = await self._summarize_pair(a.content, b.content)
                    a.content = merged_content
                    a.importance = max(a.importance, b.importance)
                    a.access_count += b.access_count
                    a.tags = list(set(a.tags + b.tags))
                    memory.delete(b.id)
                    memory.store(a)
                    merged_ids.add(b.id)
                    merged += 1
        return merged

    async def _summarize_verbose(self, entries: list[MemoryEntry], memory: LongTermMemory) -> int:
        """Summarize memories that are too long."""
        summarized = 0
        for entry in entries:
            if len(entry.content) > 500:
                try:
                    response = await self._client.messages.create(
                        model=self.model,
                        max_tokens=256,
                        system="Summarize this memory into 1-2 concise sentences preserving key facts.",
                        messages=[{"role": "user", "content": entry.content}],
                    )
                    entry.content = response.content[0].text.strip()
                    memory.store(entry)
                    summarized += 1
                except Exception as e:
                    logger.warning(f"Failed to summarize memory {entry.id}: {e}")
        return summarized

    async def _summarize_pair(self, a: str, b: str) -> str:
        """Merge two similar memories into one."""
        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=256,
                system="Merge these two similar memories into one concise memory preserving all unique information.",
                messages=[{"role": "user", "content": f"Memory 1: {a}\n\nMemory 2: {b}"}],
            )
            return response.content[0].text.strip()
        except Exception:
            return f"{a} | {b}"

    def _text_similarity(self, a: str, b: str) -> float:
        """Simple word-overlap similarity."""
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)
