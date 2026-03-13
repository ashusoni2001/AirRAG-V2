"""Conversation history tool: lets the agent search past turns across all sessions."""

from __future__ import annotations

from airrag.conversation.engine import ToolDef
from airrag.store.state_store import StateStore


def create_conversation_history_tool(
    state_store: StateStore, default_user_id: str = "default_user",
) -> ToolDef:
    """Create the conversation_history tool for the agent.

    Allows the agent to search raw conversation turns across all sessions
    for a user. Supports filtering by role (user/assistant) and keyword.

    The user_id is injected by the engine at call time via _user_id kwarg.
    """

    async def handler(
        query: str = "",
        last_n: int = 10,
        role: str = "",
        **kwargs,
    ) -> str:
        user_id = kwargs.get("_user_id", default_user_id)

        last_n = max(1, min(last_n, 50))

        role_filter = role if role in ("user", "assistant") else None
        keyword = query.strip() if query.strip() else None

        results = state_store.get_user_turns(
            user_id=user_id,
            limit=last_n,
            role_filter=role_filter,
            keyword=keyword,
        )

        if not results:
            if keyword:
                return f"No conversation history found matching '{keyword}'."
            return "No conversation history found."

        # Reverse to chronological order (oldest first) for natural reading
        lines = []
        for turn, session_title in reversed(results):
            session_label = session_title or turn.session_id[:16]
            timestamp = turn.created_at[:19].replace("T", " ") if turn.created_at else ""
            role_label = "You" if turn.role == "user" else "Assistant"
            content = turn.content
            if len(content) > 300:
                content = content[:297] + "..."
            lines.append(f"[{timestamp}] ({session_label}) **{role_label}**: {content}")

        header = f"## Conversation history ({len(results)} turns)"
        if keyword:
            header += f" matching '{keyword}'"
        header += ":"

        return header + "\n" + "\n\n".join(lines)

    return ToolDef(
        name="conversation_history",
        description=(
            "Search the user's conversation history across all past sessions. "
            "Use this when the user asks about their previous questions, past discussions, "
            "or wants to recall what was said in earlier conversations. "
            "You can filter by keyword (query), number of recent turns (last_n), "
            "and role ('user' for questions only, 'assistant' for answers only)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Optional keyword to search for in conversation history. "
                        "Leave empty to get the most recent turns."
                    ),
                },
                "last_n": {
                    "type": "integer",
                    "description": "Number of recent turns to retrieve (default 10, max 50).",
                },
                "role": {
                    "type": "string",
                    "enum": ["", "user", "assistant"],
                    "description": (
                        "Filter by role. 'user' for only user questions, "
                        "'assistant' for only assistant responses, empty for both."
                    ),
                },
            },
            "required": [],
        },
        handler=handler,
    )
