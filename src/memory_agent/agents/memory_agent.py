"""Memory agent that automatically stores, retrieves, and uses memories."""

from __future__ import annotations

import logging
from typing import Any

import anthropic

from memory_agent.core.memory import ShortTermMemory, WorkingMemory, LongTermMemory, MemoryEntry
from memory_agent.core.importance import ImportanceScorer
from memory_agent.core.consolidation import MemoryConsolidator

logger = logging.getLogger(__name__)


class MemoryAgent:
    """Agent with persistent memory across conversations."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self.short_term = ShortTermMemory()
        self.working = WorkingMemory()
        self.long_term = LongTermMemory()
        self.scorer = ImportanceScorer()
        self.consolidator = MemoryConsolidator(model=model)
        self._client = anthropic.AsyncAnthropic()

    async def store(self, content: str, tags: list[str] | None = None, importance: float | None = None) -> MemoryEntry:
        """Store a new memory."""
        entry = MemoryEntry(content=content, tags=tags or [], source="user")
        if importance is not None:
            entry.importance = importance
        else:
            entry.importance = self.scorer.score(entry)

        self.short_term.add(content, tags=tags or [])
        self.long_term.store(entry)

        if entry.importance >= 0.7:
            self.working.add(entry)

        logger.info(f"Stored memory {entry.id} (importance: {entry.importance:.2f})")
        return entry

    async def recall(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """Recall relevant memories for a query."""
        # Search long-term memory
        lt_results = self.long_term.search(query, top_k=top_k)

        # Also check working memory
        working_entries = self.working.get_all()
        working_matches = [
            e for e in working_entries
            if any(w in e.content.lower() for w in query.lower().split())
        ]

        # Combine and deduplicate
        seen: set[str] = set()
        results: list[MemoryEntry] = []

        for match in working_matches:
            if match.id not in seen:
                match.touch()
                results.append(match)
                seen.add(match.id)

        for sr in lt_results:
            if sr.entry.id not in seen:
                sr.entry.touch()
                results.append(sr.entry)
                seen.add(sr.entry.id)

        return results[:top_k]

    async def chat(self, message: str) -> str:
        """Chat with memory-augmented context."""
        # Store the message
        self.short_term.add(message, source="user")

        # Recall relevant memories
        memories = await self.recall(message, top_k=5)
        memory_context = "\n".join(f"- {m.content}" for m in memories) if memories else "No relevant memories."

        # Recent conversation
        recent = self.short_term.get_recent(5)
        conv_context = "\n".join(f"- {r.content}" for r in recent[:-1]) if len(recent) > 1 else ""

        system = (
            "You have access to memories from past interactions. Use them naturally.\n\n"
            f"Relevant memories:\n{memory_context}\n\n"
            f"Recent conversation:\n{conv_context}" if conv_context else
            f"You have access to memories from past interactions. Use them naturally.\n\nRelevant memories:\n{memory_context}"
        )

        response = await self._client.messages.create(
            model=self.model, max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": message}],
        )
        reply = response.content[0].text

        # Store the response
        self.short_term.add(reply, source="assistant")

        # Extract and store important information
        await self._auto_memorize(message, reply)
        return reply

    async def reflect(self) -> str:
        """Consolidate memories and return a summary."""
        result = await self.consolidator.consolidate(self.long_term)
        self.scorer.apply_decay(self.long_term.get_all())
        return (
            f"Reflected on memories: pruned {result.pruned_count}, "
            f"merged {result.merged_count}, summarized {result.summarized_count}"
        )

    async def _auto_memorize(self, user_msg: str, assistant_msg: str) -> None:
        """Automatically extract and store important information from conversation."""
        try:
            response = await self._client.messages.create(
                model=self.model, max_tokens=256,
                system=(
                    "Extract key facts, preferences, or decisions from this exchange. "
                    "Return one fact per line, or NONE if nothing worth remembering."
                ),
                messages=[{"role": "user", "content": f"User: {user_msg}\nAssistant: {assistant_msg}"}],
            )
            text = response.content[0].text.strip()
            if text.upper() != "NONE":
                for line in text.split("\n"):
                    fact = line.strip().lstrip("- ")
                    if fact and len(fact) > 10:
                        await self.store(fact, tags=["auto_extracted"], importance=0.6)
        except Exception as e:
            logger.debug(f"Auto-memorize failed: {e}")

    def get_stats(self) -> dict[str, Any]:
        return {
            "short_term": self.short_term.size,
            "working": self.working.size,
            "long_term": self.long_term.size,
            "long_term_stats": self.long_term.get_stats(),
        }
