"""Vector memory store wrapping ChromaDB for semantic search."""

from __future__ import annotations

import logging
from typing import Any

from memory_agent.core.memory import MemoryEntry, MemorySearchResult

logger = logging.getLogger(__name__)


class VectorMemoryStore:
    """Persistent vector store for long-term semantic memory search."""

    def __init__(self, collection_name: str = "memories", persist_dir: str = "./memory_store"):
        self._collection_name = collection_name
        self._persist_dir = persist_dir
        self._client = None
        self._collection = None

    def _ensure_client(self) -> None:
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def store(self, entry: MemoryEntry) -> None:
        """Store a memory entry in the vector store."""
        self._ensure_client()
        metadata = {
            "importance": entry.importance,
            "created_at": entry.created_at,
            "source": entry.source,
            "access_count": entry.access_count,
            **{f"tag_{i}": t for i, t in enumerate(entry.tags[:5])},
        }
        self._collection.upsert(
            ids=[entry.id],
            documents=[entry.content],
            metadatas=[metadata],
        )

    def search(self, query: str, top_k: int = 10, min_importance: float = 0.0) -> list[MemorySearchResult]:
        """Semantic search for memories."""
        self._ensure_client()
        where = {"importance": {"$gte": min_importance}} if min_importance > 0 else None

        kwargs: dict[str, Any] = {"query_texts": [query], "n_results": top_k}
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        search_results: list[MemorySearchResult] = []

        if results and results["ids"]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance
                content = results["documents"][0][i] if results["documents"] else ""
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}

                entry = MemoryEntry(
                    id=doc_id, content=content,
                    importance=metadata.get("importance", 0.5),
                    source=metadata.get("source", ""),
                    access_count=metadata.get("access_count", 0),
                )
                search_results.append(MemorySearchResult(
                    entry=entry, relevance_score=score,
                    combined_score=score * 0.7 + entry.importance * 0.3,
                ))

        search_results.sort(key=lambda r: r.combined_score, reverse=True)
        return search_results

    def delete(self, entry_id: str) -> None:
        self._ensure_client()
        self._collection.delete(ids=[entry_id])

    def count(self) -> int:
        self._ensure_client()
        return self._collection.count()
