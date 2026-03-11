"""Recall agent specialized in answering questions using stored memories."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import anthropic

from memory_agent.core.memory import LongTermMemory, MemoryEntry

logger = logging.getLogger(__name__)


@dataclass
class RecallResult:
    answer: str
    memories_used: list[MemoryEntry] = field(default_factory=list)
    confidence: float = 0.0


class RecallAgent:
    """Answer questions using stored memories with citations."""

    def __init__(self, memory: LongTermMemory, model: str = "claude-sonnet-4-6"):
        self.memory = memory
        self.model = model
        self._client = anthropic.AsyncAnthropic()

    async def answer(self, question: str, top_k: int = 10) -> RecallResult:
        """Answer a question using stored memories."""
        results = self.memory.search(question, top_k=top_k)
        if not results:
            return RecallResult(answer="I don't have any relevant memories to answer this question.", confidence=0.0)

        memory_context = "\n".join(
            f"[Memory {i+1}] (importance: {r.entry.importance:.2f}) {r.entry.content}"
            for i, r in enumerate(results)
        )

        response = await self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=(
                "Answer the question using ONLY the provided memories. "
                "Cite memories using [Memory N] notation. "
                "If memories don't contain enough information, say so."
            ),
            messages=[{"role": "user", "content": f"Memories:\n{memory_context}\n\nQuestion: {question}"}],
        )

        answer = response.content[0].text
        memories_used = [r.entry for r in results]
        avg_score = sum(r.combined_score for r in results) / len(results) if results else 0
        confidence = min(1.0, avg_score * 1.5)

        return RecallResult(answer=answer, memories_used=memories_used, confidence=confidence)

    async def summarize_memories(self, topic: str | None = None) -> str:
        """Summarize all memories, optionally filtered by topic."""
        if topic:
            results = self.memory.search(topic, top_k=20)
            entries = [r.entry for r in results]
        else:
            entries = self.memory.get_all()

        if not entries:
            return "No memories found."

        memory_text = "\n".join(f"- {e.content}" for e in entries[:20])

        response = await self._client.messages.create(
            model=self.model,
            max_tokens=512,
            system="Summarize these memories into a coherent overview.",
            messages=[{"role": "user", "content": f"Memories:\n{memory_text}"}],
        )
        return response.content[0].text.strip()
