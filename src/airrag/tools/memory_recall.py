"""Memory recall tool: lets the agent search past interactions via semantic search."""

from __future__ import annotations

from airrag.conversation.engine import ToolDef
from airrag.conversation.memory import MemoryManager


def create_memory_recall_tool(memory_manager: MemoryManager, default_user_id: str = "default_user") -> ToolDef:
    """Create the memory_recall tool for the agent (Phase 3: semantic search).

    The user_id can be passed as an optional kwarg by the engine at call time.
    Falls back to default_user_id if not provided.
    """

    async def handler(query: str, **kwargs) -> str:
        user_id = kwargs.get("_user_id", default_user_id)
        memories = memory_manager.retrieve_relevant(user_id, query, top_k=10)

        if not memories:
            return "No relevant memories found from previous sessions."

        lines = []
        for m in memories:
            lines.append(f"- [{m.category}] {m.fact} (confidence: {m.confidence:.2f})")

        return "## Memories from previous sessions:\n" + "\n".join(lines)

    return ToolDef(
        name="memory_recall",
        description=(
            "Search the user's memories from previous conversation sessions. "
            "Use this to recall past preferences, decisions, or context "
            "that the user has shared before."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to search for in past memories.",
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )
