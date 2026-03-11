# Memory Agent

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Persistent memory for AI agents** — Multi-tier memory system with consolidation, importance scoring, and semantic recall.

## Architecture

```
┌──────────────────────────────────────────────┐
│            Memory Agent                      │
│  Auto-store │ Retrieve │ Reflect │ Recall    │
├──────────────────────────────────────────────┤
│           Memory Core                        │
│  ┌──────────────┐  ┌───────────────────────┐ │
│  │ Short-Term   │  │  Working Memory       │ │
│  │ Conv Buffer  │  │  Active Context       │ │
│  └──────────────┘  └───────────────────────┘ │
│  ┌──────────────────────────────────────────┐ │
│  │       Long-Term Memory (Persistent)      │ │
│  │  Vector Store  │  Graph Store            │ │
│  └──────────────────────────────────────────┘ │
├──────────────────────────────────────────────┤
│  Consolidation │ Importance Scoring │ Decay  │
└──────────────────────────────────────────────┘
```

## Features

- **Multi-Tier Memory** — Short-term, working, and long-term memory
- **Importance Scoring** — Rate memories by recency, frequency, relevance
- **Consolidation** — Periodically compress and summarize memories
- **Semantic Search** — Vector-based memory retrieval with metadata filters
- **Graph Memory** — Relational/episodic memory with entity linking

## Quick Start

```python
from memory_agent import MemoryAgent

agent = MemoryAgent()
await agent.store("The user prefers Python over JavaScript")
memories = await agent.recall("programming preferences")
```

## License

MIT
