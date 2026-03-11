"""Multi-tier memory system: short-term, working, and long-term."""

from __future__ import annotations

import time
import uuid
import logging
from collections import deque
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class MemoryEntry(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    content: str
    metadata: dict[str, Any] = {}
    importance: float = 0.5
    created_at: float = Field(default_factory=time.time)
    last_accessed: float = Field(default_factory=time.time)
    access_count: int = 0
    source: str = ""
    tags: list[str] = Field(default_factory=list)

    def touch(self) -> None:
        self.last_accessed = time.time()
        self.access_count += 1


class MemoryQuery(BaseModel):
    query: str
    top_k: int = 10
    min_importance: float = 0.0
    tags: list[str] = Field(default_factory=list)
    source: str | None = None


class MemorySearchResult(BaseModel):
    entry: MemoryEntry
    relevance_score: float
    combined_score: float = 0.0


class ShortTermMemory:
    """Conversation buffer with limited capacity (FIFO)."""

    def __init__(self, capacity: int = 50):
        self.capacity = capacity
        self._buffer: deque[MemoryEntry] = deque(maxlen=capacity)

    def add(self, content: str, **kwargs: Any) -> MemoryEntry:
        entry = MemoryEntry(content=content, source="short_term", **kwargs)
        self._buffer.append(entry)
        return entry

    def get_recent(self, n: int = 10) -> list[MemoryEntry]:
        items = list(self._buffer)
        return items[-n:]

    def search(self, query: str) -> list[MemoryEntry]:
        query_lower = query.lower()
        return [e for e in self._buffer if query_lower in e.content.lower()]

    def clear(self) -> None:
        self._buffer.clear()

    @property
    def size(self) -> int:
        return len(self._buffer)


class WorkingMemory:
    """Active context — important items currently being used."""

    def __init__(self, max_items: int = 20):
        self.max_items = max_items
        self._items: dict[str, MemoryEntry] = {}

    def add(self, entry: MemoryEntry) -> None:
        if len(self._items) >= self.max_items:
            # Evict lowest importance
            lowest = min(self._items.values(), key=lambda e: e.importance)
            del self._items[lowest.id]
        self._items[entry.id] = entry

    def get(self, entry_id: str) -> MemoryEntry | None:
        entry = self._items.get(entry_id)
        if entry:
            entry.touch()
        return entry

    def get_all(self) -> list[MemoryEntry]:
        return sorted(self._items.values(), key=lambda e: e.importance, reverse=True)

    def remove(self, entry_id: str) -> None:
        self._items.pop(entry_id, None)

    def clear(self) -> None:
        self._items.clear()

    @property
    def size(self) -> int:
        return len(self._items)


class LongTermMemory:
    """Persistent memory backed by vector store."""

    def __init__(self):
        self._memories: dict[str, MemoryEntry] = {}

    def store(self, entry: MemoryEntry) -> None:
        self._memories[entry.id] = entry

    def retrieve(self, entry_id: str) -> MemoryEntry | None:
        entry = self._memories.get(entry_id)
        if entry:
            entry.touch()
        return entry

    def search(self, query: str, top_k: int = 10, min_importance: float = 0.0) -> list[MemorySearchResult]:
        """Simple text search (replaced by vector search when store is configured)."""
        query_lower = query.lower()
        results: list[MemorySearchResult] = []

        for entry in self._memories.values():
            if entry.importance < min_importance:
                continue
            content_lower = entry.content.lower()
            if query_lower in content_lower:
                words_query = set(query_lower.split())
                words_content = set(content_lower.split())
                overlap = len(words_query & words_content) / max(len(words_query), 1)
                results.append(MemorySearchResult(
                    entry=entry,
                    relevance_score=overlap,
                    combined_score=overlap * 0.7 + entry.importance * 0.3,
                ))

        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results[:top_k]

    def delete(self, entry_id: str) -> None:
        self._memories.pop(entry_id, None)

    def get_all(self) -> list[MemoryEntry]:
        return list(self._memories.values())

    @property
    def size(self) -> int:
        return len(self._memories)

    def get_stats(self) -> dict[str, Any]:
        entries = list(self._memories.values())
        if not entries:
            return {"total": 0}
        avg_importance = sum(e.importance for e in entries) / len(entries)
        tags = set()
        for e in entries:
            tags.update(e.tags)
        return {
            "total": len(entries),
            "avg_importance": round(avg_importance, 3),
            "unique_tags": list(tags),
            "avg_access_count": round(sum(e.access_count for e in entries) / len(entries), 1),
        }
