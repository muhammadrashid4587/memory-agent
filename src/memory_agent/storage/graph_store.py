"""Graph-based memory store for relational/episodic memory."""

from __future__ import annotations

import logging
from typing import Any

import networkx as nx

from memory_agent.core.memory import MemoryEntry

logger = logging.getLogger(__name__)


class GraphMemoryStore:
    """Store memories as a knowledge graph with entity linking."""

    def __init__(self):
        self._graph = nx.DiGraph()
        self._entries: dict[str, MemoryEntry] = {}

    def store(self, entry: MemoryEntry, entities: list[str] | None = None, relations: list[tuple[str, str, str]] | None = None) -> None:
        """Store a memory with entity links and relations."""
        self._entries[entry.id] = entry
        self._graph.add_node(entry.id, type="memory", content=entry.content[:100], importance=entry.importance)

        # Link to entities
        for entity in (entities or []):
            entity_id = f"entity:{entity.lower()}"
            if not self._graph.has_node(entity_id):
                self._graph.add_node(entity_id, type="entity", name=entity)
            self._graph.add_edge(entry.id, entity_id, relation="mentions")

        # Add explicit relations
        for src, rel, tgt in (relations or []):
            src_id = f"entity:{src.lower()}"
            tgt_id = f"entity:{tgt.lower()}"
            if not self._graph.has_node(src_id):
                self._graph.add_node(src_id, type="entity", name=src)
            if not self._graph.has_node(tgt_id):
                self._graph.add_node(tgt_id, type="entity", name=tgt)
            self._graph.add_edge(src_id, tgt_id, relation=rel)

    def get_related_memories(self, entity: str, max_depth: int = 2) -> list[MemoryEntry]:
        """Get memories related to an entity."""
        entity_id = f"entity:{entity.lower()}"
        if entity_id not in self._graph:
            return []

        memory_ids: set[str] = set()
        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(entity_id, 0)]

        while queue:
            node, depth = queue.pop(0)
            if node in visited or depth > max_depth:
                continue
            visited.add(node)

            node_data = self._graph.nodes.get(node, {})
            if node_data.get("type") == "memory":
                memory_ids.add(node)

            if depth < max_depth:
                for neighbor in list(self._graph.successors(node)) + list(self._graph.predecessors(node)):
                    if neighbor not in visited:
                        queue.append((neighbor, depth + 1))

        return [self._entries[mid] for mid in memory_ids if mid in self._entries]

    def get_entity_network(self, entity: str) -> dict[str, Any]:
        """Get the network of entities connected to a given entity."""
        entity_id = f"entity:{entity.lower()}"
        if entity_id not in self._graph:
            return {"entity": entity, "connections": []}

        connections: list[dict[str, str]] = []
        for successor in self._graph.successors(entity_id):
            edge_data = self._graph[entity_id][successor]
            node_data = self._graph.nodes[successor]
            connections.append({
                "target": node_data.get("name", successor),
                "relation": edge_data.get("relation", "related"),
                "type": node_data.get("type", "unknown"),
            })

        for predecessor in self._graph.predecessors(entity_id):
            edge_data = self._graph[predecessor][entity_id]
            node_data = self._graph.nodes[predecessor]
            connections.append({
                "source": node_data.get("name", predecessor),
                "relation": edge_data.get("relation", "related"),
                "type": node_data.get("type", "unknown"),
            })

        return {"entity": entity, "connections": connections}

    def search_entities(self, query: str) -> list[str]:
        """Search for entities by name."""
        query_lower = query.lower()
        results: list[str] = []
        for node, data in self._graph.nodes(data=True):
            if data.get("type") == "entity":
                name = data.get("name", "")
                if query_lower in name.lower():
                    results.append(name)
        return results

    def get_stats(self) -> dict[str, Any]:
        memory_nodes = sum(1 for _, d in self._graph.nodes(data=True) if d.get("type") == "memory")
        entity_nodes = sum(1 for _, d in self._graph.nodes(data=True) if d.get("type") == "entity")
        return {
            "total_nodes": self._graph.number_of_nodes(),
            "memory_nodes": memory_nodes,
            "entity_nodes": entity_nodes,
            "edges": self._graph.number_of_edges(),
        }
