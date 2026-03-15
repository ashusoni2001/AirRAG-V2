"""Context window management: assemble messages within token budget."""

from __future__ import annotations

import tiktoken

from airrag.config import ConversationConfig
from airrag.types import Memory, Message, Role, Turn

# Lazy-loaded tiktoken encoder
_enc = None


def _get_encoder():
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding("cl100k_base")
    return _enc


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken."""
    return len(_get_encoder().encode(text))


# Default system prompt for the conversational agent
DEFAULT_SYSTEM_PROMPT = """You are AirRAG, an intelligent assistant with access to the organization's knowledge base. You help users find information, analyze data, compare products, and make informed decisions.

## Your capabilities:
- Search the knowledge base for relevant information (rag_search)
- Analyze structured data — tables, comparisons, statistics (analyze_data)
- Remember important details from past conversations (memory_recall)
- Search conversation history across all sessions (conversation_history)

## Guidelines:
- ALWAYS use the citation markers [1], [2], [3] etc. from the retrieved data in your response. Every claim from the knowledge base MUST have an inline citation marker.
- When comparing items, present data in markdown tables
- Be analytically rigorous — use exact numbers from the data, don't approximate
- If the knowledge base doesn't contain relevant information, say so clearly
- Generate markdown tables for structured comparisons
- Be concise and direct. Lead with the answer.
- When the user asks about past questions, conversations, or what was discussed before, use the conversation_history tool
"""


def build_context(
    config: ConversationConfig,
    history_turns: list[Turn],
    user_message: str,
    memories: list[Memory] | None = None,
    max_context_tokens: int = 128000,
) -> list[Message]:
    """Assemble the full message list for an LLM call.

    Order:
    1. System prompt
    2. Memory context (cross-session facts)
    3. Conversation history (recent turns)
    4. Current user message

    Token budget is managed by truncating history from the oldest end.
    """
    messages: list[Message] = []

    # 1. System prompt
    system_text = config.system_prompt or DEFAULT_SYSTEM_PROMPT
    if memories:
        memory_text = _format_memories(memories)
        system_text += f"\n\n## Context from previous sessions:\n{memory_text}"
    messages.append(Message(role=Role.SYSTEM, content=system_text))

    # 2. Conversation history (most recent turns, budget-aware)
    history_messages = _turns_to_messages(history_turns)
    history_budget = max_context_tokens - _count_tokens(system_text) - _count_tokens(user_message) - 500  # headroom
    history_messages = _trim_to_budget(history_messages, max_tokens=history_budget)
    messages.extend(history_messages)

    # 3. Current user message
    messages.append(Message(role=Role.USER, content=user_message))

    return messages


def _format_memories(memories: list[Memory]) -> str:
    if not memories:
        return "No relevant memories from previous sessions."
    lines = []
    for m in memories:
        lines.append(f"- [{m.category}] {m.fact}")
    return "\n".join(lines)


def _turns_to_messages(turns: list[Turn]) -> list[Message]:
    """Convert stored turns back to Message objects."""
    messages = []
    for t in turns:
        role = Role(t.role)
        messages.append(Message(role=role, content=t.content))
    return messages


def _trim_to_budget(messages: list[Message], max_tokens: int) -> list[Message]:
    """Trim history from the oldest end to fit within token budget."""
    if max_tokens <= 0:
        return []

    total = sum(_count_tokens(m.content) for m in messages)
    if total <= max_tokens:
        return messages

    # Drop oldest messages first
    trimmed = list(messages)
    while trimmed and total > max_tokens:
        dropped = trimmed.pop(0)
        total -= _count_tokens(dropped.content)

    return trimmed
