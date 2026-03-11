"""Example: Agent maintaining memory across conversations."""

import asyncio
from memory_agent.agents.memory_agent import MemoryAgent


async def main():
    agent = MemoryAgent()

    # Store some initial memories
    await agent.store("User's name is Alex", tags=["identity"], importance=0.9)
    await agent.store("User prefers Python over JavaScript", tags=["preference"], importance=0.8)
    await agent.store("User is working on a machine learning project", tags=["project"], importance=0.7)

    print("Stored initial memories\n")
    print(f"Stats: {agent.get_stats()}\n")

    # Chat with memory context
    response = await agent.chat("What programming language should I use for my project?")
    print(f"Agent: {response}\n")

    # Recall specific memories
    memories = await agent.recall("programming preferences")
    print("Recalled memories:")
    for m in memories:
        print(f"  - {m.content} (importance: {m.importance:.2f})")

    # Reflect and consolidate
    summary = await agent.reflect()
    print(f"\n{summary}")


if __name__ == "__main__":
    asyncio.run(main())
