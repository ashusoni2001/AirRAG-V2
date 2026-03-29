"""Context window management: assemble messages within token budget."""

from __future__ import annotations

import logging
import tiktoken

log = logging.getLogger(__name__)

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


def estimate_tool_tokens(tool_defs: list[dict] | None) -> int:
    """Estimate the token cost of tool definitions sent in the API call.

    Tool defs are passed separately to the LLM API but consume context window tokens.
    This estimate allows the context builder to account for them in the budget.
    """
    if not tool_defs:
        return 0
    import json
    tool_json = json.dumps(tool_defs)
    return _count_tokens(tool_json)


def derive_max_turns(
    max_context_tokens: int,
    system_prompt_tokens: int,
    tool_tokens: int,
    generation_reserve: int = 1500,
    avg_tokens_per_turn: int = 150,
    configured_max: int = 50,
) -> int:
    """Derive appropriate max history turns from model context window.

    For large models (128K+), returns the configured max.
    For small models (<=16K), caps aggressively to ensure reliable tool calling
    by reducing attention competition with history.
    """
    available = max_context_tokens - system_prompt_tokens - tool_tokens - generation_reserve - 200
    if available <= 0:
        return 2

    computed = available // avg_tokens_per_turn
    # Small-context models need aggressive caps for reliable tool-calling
    if max_context_tokens <= 8192:
        computed = min(computed, 4)
    elif max_context_tokens <= 16384:
        computed = min(computed, 10)

    return min(max(computed, 2), configured_max)


from airrag.conversation.prompts import STANDARD_PROMPT as DEFAULT_SYSTEM_PROMPT
from airrag.conversation.prompts import get_prompt_profile, get_tool_descriptions


def build_context(
    config: ConversationConfig,
    history_turns: list[Turn],
    user_message: str,
    memories: list[Memory] | None = None,
    max_context_tokens: int = 128000,
    tool_names_and_descriptions: list[tuple[str, str]] | None = None,
    tool_tokens: int = 0,
    generation_reserve: int = 1500,
    provider: str = "",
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

    # 1. System prompt — inject dynamic tools list
    if config.system_prompt:
        system_text = config.system_prompt
        _profile_name = "custom"
    elif provider:
        system_text = get_prompt_profile(provider, max_context_tokens)
        if provider == "anthropic":
            _profile_name = "claude"
        elif provider in ("ollama", "local") and max_context_tokens <= 16384:
            _profile_name = "small"
        else:
            _profile_name = "standard"
    else:
        system_text = DEFAULT_SYSTEM_PROMPT
        _profile_name = "standard"
    log.info(f"Prompt profile: {_profile_name} (provider={provider}, ctx={max_context_tokens})")
    if tool_names_and_descriptions:
        # Apply profile-specific tool description overrides
        desc_overrides = get_tool_descriptions(provider, max_context_tokens) if provider else {}
        tools_lines = "\n".join(
            f"- `{name}` — {desc_overrides.get(name, desc)}"
            for name, desc in tool_names_and_descriptions
        )
    else:
        # Fallback: generic description if no tools provided
        tools_lines = "- (No tools currently available)"
    system_text = system_text.replace("{tools_list}", tools_lines)
    if memories:
        memory_text = _format_memories(memories)
        system_text += f"\n\n## Context from previous sessions:\n{memory_text}"
    messages.append(Message(role=Role.SYSTEM, content=system_text))

    # 2. Conversation history (most recent turns, budget-aware)
    history_messages = _turns_to_messages(history_turns)
    history_budget = max_context_tokens - _count_tokens(system_text) - _count_tokens(user_message) - tool_tokens - generation_reserve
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
