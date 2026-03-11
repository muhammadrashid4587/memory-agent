"""FastAPI server for the memory agent."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from memory_agent.core.memory import LongTermMemory, MemoryEntry
from memory_agent.agents.memory_agent import MemoryAgent

app = FastAPI(title="Memory Agent API", version="0.1.0")
agent = MemoryAgent()


class StoreRequest(BaseModel):
    content: str
    tags: list[str] = []
    importance: float | None = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/memories")
async def store_memory(request: StoreRequest):
    entry = await agent.store(request.content, tags=request.tags, importance=request.importance)
    return {"id": entry.id, "importance": entry.importance}


@app.post("/search")
async def search_memories(request: SearchRequest):
    memories = await agent.recall(request.query, top_k=request.top_k)
    return {"results": [{"id": m.id, "content": m.content, "importance": m.importance} for m in memories]}


@app.post("/chat")
async def chat(request: ChatRequest):
    reply = await agent.chat(request.message)
    return {"reply": reply}


@app.post("/consolidate")
async def consolidate():
    summary = await agent.reflect()
    return {"summary": summary}


@app.get("/stats")
async def stats():
    return agent.get_stats()
