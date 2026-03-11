"""Tests for memory system, importance scoring, and stores."""

import time
import pytest
from memory_agent.core.memory import ShortTermMemory, WorkingMemory, LongTermMemory, MemoryEntry
from memory_agent.core.importance import ImportanceScorer
from memory_agent.storage.graph_store import GraphMemoryStore


class TestShortTermMemory:
    def test_add_and_retrieve(self):
        stm = ShortTermMemory(capacity=5)
        stm.add("Hello")
        stm.add("World")
        assert stm.size == 2
        recent = stm.get_recent(1)
        assert recent[0].content == "World"

    def test_capacity_limit(self):
        stm = ShortTermMemory(capacity=3)
        for i in range(5):
            stm.add(f"item {i}")
        assert stm.size == 3

    def test_search(self):
        stm = ShortTermMemory()
        stm.add("Python is great")
        stm.add("JavaScript is popular")
        results = stm.search("Python")
        assert len(results) == 1


class TestWorkingMemory:
    def test_add_and_evict(self):
        wm = WorkingMemory(max_items=2)
        e1 = MemoryEntry(content="low", importance=0.1)
        e2 = MemoryEntry(content="high", importance=0.9)
        e3 = MemoryEntry(content="mid", importance=0.5)
        wm.add(e1)
        wm.add(e2)
        wm.add(e3)
        assert wm.size == 2
        # Low importance should be evicted
        entries = wm.get_all()
        assert all(e.importance >= 0.5 for e in entries)


class TestLongTermMemory:
    def test_store_and_search(self):
        ltm = LongTermMemory()
        ltm.store(MemoryEntry(content="User prefers Python", importance=0.8))
        ltm.store(MemoryEntry(content="Meeting at 3pm", importance=0.5))
        results = ltm.search("Python")
        assert len(results) == 1
        assert "Python" in results[0].entry.content

    def test_stats(self):
        ltm = LongTermMemory()
        ltm.store(MemoryEntry(content="fact 1", importance=0.8, tags=["fact"]))
        ltm.store(MemoryEntry(content="fact 2", importance=0.6, tags=["fact"]))
        stats = ltm.get_stats()
        assert stats["total"] == 2


class TestImportanceScorer:
    def test_recency_boost(self):
        scorer = ImportanceScorer()
        recent = MemoryEntry(content="new", last_accessed=time.time())
        old = MemoryEntry(content="old", last_accessed=time.time() - 86400 * 30)
        assert scorer.score(recent) > scorer.score(old)

    def test_salience_markers(self):
        scorer = ImportanceScorer()
        important = MemoryEntry(content="This is critically important to remember always")
        mundane = MemoryEntry(content="The weather was nice today")
        assert scorer.score(important) > scorer.score(mundane)

    def test_relevance_context(self):
        scorer = ImportanceScorer()
        entry = MemoryEntry(content="Python programming best practices")
        high = scorer.score(entry, context="Python coding")
        low = scorer.score(entry, context="cooking recipes")
        assert high > low


class TestGraphMemoryStore:
    def test_store_and_retrieve(self):
        store = GraphMemoryStore()
        entry = MemoryEntry(content="Alice works at Acme Corp")
        store.store(entry, entities=["Alice", "Acme Corp"], relations=[("Alice", "works_at", "Acme Corp")])
        related = store.get_related_memories("Alice")
        assert len(related) == 1

    def test_entity_network(self):
        store = GraphMemoryStore()
        entry = MemoryEntry(content="test")
        store.store(entry, entities=["A", "B"], relations=[("A", "knows", "B")])
        network = store.get_entity_network("A")
        assert len(network["connections"]) >= 1

    def test_search_entities(self):
        store = GraphMemoryStore()
        entry = MemoryEntry(content="test")
        store.store(entry, entities=["Machine Learning", "Deep Learning"])
        results = store.search_entities("Learning")
        assert len(results) == 2
