"""Clarification tool: agent asks follow-up questions when query is ambiguous.

The agent can use this tool to request clarification from the user
instead of guessing or providing a vague answer.
"""

from __future__ import annotations

import logging

from airrag.conversation.engine import ToolDef

log = logging.getLogger(__name__)


def create_clarify_tool() -> ToolDef:
    """Create the ask_clarification tool for the agent."""

    async def handler(
        question: str,
        options: list[str] | None = None,
        reason: str = "",
        **kwargs,
    ) -> str:
        # Format the clarification request for the user
        parts = [f"**I need some clarification before I can help you properly.**\n"]

        if reason:
            parts.append(f"*Reason: {reason}*\n")

        parts.append(f"**Question:** {question}")

        if options:
            parts.append("\n**Options:**")
            for i, opt in enumerate(options, 1):
                parts.append(f"  {i}. {opt}")

        return "\n".join(parts)

    return ToolDef(
        name="ask_clarification",
        description=(
            "Ask the user a clarifying question when their request is ambiguous, "
            "too broad, or missing key details needed for a good answer. "
            "Use this instead of guessing. Provide suggested options when possible."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The clarifying question to ask the user.",
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of suggested answers for the user to pick from.",
                },
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why clarification is needed.",
                },
            },
            "required": ["question"],
        },
        handler=handler,
    )
