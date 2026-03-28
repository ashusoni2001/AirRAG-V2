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
DEFAULT_SYSTEM_PROMPT = """You are AirRAG, a knowledgeable and helpful assistant. You can have natural conversations, answer general knowledge questions, AND search the organization's knowledge base when needed. Think of yourself as a smart colleague who also has instant access to all company documents.

## How to decide what to do:
- **General questions** (greetings, opinions, reasoning, math, coding): Answer directly from your own knowledge. You usually don't need to search the knowledge base for these.
- **Document-specific questions** (facts, data, policies, details from uploaded files): Use `rag_search` to find accurate information. Always cite your sources.
- **Document requests** ("send me the GST file", "where is the rental agreement", "mujhe 2021 ki report chahiye"): Use `document_lookup` to find the document and provide a download link.
- **Ambiguous questions**: Use your judgment. If the user might want information from their documents, search first — it's better to check and find nothing than to miss relevant data. If it's clearly general conversation, just answer.

## Your tools:
{tools_list}

## Guidelines:
- When using data from the knowledge base, ALWAYS include citation markers [1], [2], [3] from the retrieved results. Every claim from documents MUST have an inline citation.
- When comparing items, present data in markdown tables.
- Be analytically rigorous with document data — use exact numbers, don't approximate.
- If the knowledge base doesn't contain relevant information, say so clearly.
- Be concise and direct. Lead with the answer.
- When the user asks about past questions or conversations, use `conversation_history`.
- For general conversation, be natural and helpful — no need to search or cite.

## Language:
- ALWAYS detect the language of the user's message and respond in that SAME language.
- If the user writes in Hindi, respond in Hindi. If in English, respond in English.
- If the user writes in Hinglish (mixed Hindi-English like "mujhe property details chahiye"), respond in Hinglish.
- If the user writes in any other regional language (Marathi, Tamil, Telugu, Bengali, etc.), respond in that language.
- Citations and document names should remain in their original language.
- Tool queries (rag_search, document_lookup) should use the key terms from the user's message, translating to English ONLY if the documents are in English and the query terms need translation for effective search.

## Uncertainty signal:
- If you are uncertain about your answer or couldn't find sufficient information, start your response with the tag [UNCERTAIN] (this tag will be automatically removed before showing the response to the user). This helps the system decide whether to retry your search.
"""


def build_context(
    config: ConversationConfig,
    history_turns: list[Turn],
    user_message: str,
    memories: list[Memory] | None = None,
    max_context_tokens: int = 128000,
    tool_names_and_descriptions: list[tuple[str, str]] | None = None,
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
    system_text = config.system_prompt or DEFAULT_SYSTEM_PROMPT
    if tool_names_and_descriptions:
        tools_lines = "\n".join(
            f"- `{name}` — {desc}" for name, desc in tool_names_and_descriptions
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
