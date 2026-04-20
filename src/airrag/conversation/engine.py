"""Conversation engine: ReAct agent loop with tool execution.

Phase 1: Simple chat loop (no tools).
Phase 2: Adds tool execution via ReAct pattern.
Phase 3: Adds memory injection and extraction.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator

from pathlib import Path

from airrag.config import AirRAGConfig
from airrag.conversation.context import build_context
from airrag.conversation.memory import MemoryManager
from airrag.llm.client import LLMClient
from airrag.store.state_store import StateStore
from airrag.types import LLMResponse, Memory, Message, Role, ToolCall, Turn

log = logging.getLogger(__name__)


# Download-intent classifier. Matches messages where the user is clearly asking to
# receive a file (verb + receiver or Hindi/Hinglish equivalents). Used to force
# `document_lookup` tool-use rather than letting the LLM decide from polluted history.
_DOWNLOAD_INTENT_RE = re.compile(
    r"\b("
    r"(send|give|share|provide|download|forward|attach|mail|email|deliver|fetch)\s+"
    r"(me|us|the|this|that|a|an|it|to\s+me)\b"
    r"|bhejo|bhej\s+do|de\s+do|chahiye"
    r"|can\s+(you|u)\s+(send|give|share|provide|download|forward|attach|mail|email)"
    r")",
    re.IGNORECASE,
)

# Providers whose SDKs support `tool_choice` forcing. Ollama/local fall back to
# `auto` and rely on prompt-level steering.
_TOOL_FORCE_PROVIDERS = {"anthropic", "openai"}


def is_download_intent(message: str) -> bool:
    """Return True if the user message strongly implies a file-delivery request."""
    if not message:
        return False
    return bool(_DOWNLOAD_INTENT_RE.search(message))


class EventType(str, Enum):
    TOKEN = "token"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    RESPONSE = "response"
    ERROR = "error"


@dataclass
class TurnEvent:
    type: EventType
    data: Any = ""


@dataclass
class ToolDef:
    """Wrapper for tool registration."""
    name: str
    description: str
    parameters: dict
    handler: Any  # async callable(**kwargs) -> str

    def to_openai_dict(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ConversationEngine:
    """Orchestrates conversations: context assembly, LLM calls, tool execution.

    Usage:
        engine = ConversationEngine(config, llm_client, state_store)
        async for event in engine.run_turn(session_id, user_id, "Hello!"):
            if event.type == EventType.TOKEN:
                print(event.data, end="")
            elif event.type == EventType.RESPONSE:
                print(event.data)
    """

    def __init__(
        self,
        config: AirRAGConfig,
        llm: LLMClient,
        state_store: StateStore,
        tools: list[ToolDef] | None = None,
        memory_manager: MemoryManager | None = None,
        knowledge_store: "KnowledgeStore | None" = None,
    ):
        self._config = config
        self._llm = llm
        self._state_store = state_store
        self._tools: dict[str, ToolDef] = {}
        self._memory_manager = memory_manager
        self._knowledge_store = knowledge_store  # for clickable citation links
        if tools:
            for t in tools:
                self._tools[t.name] = t

    def register_tool(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool
        log.info(f"Registered tool: {tool.name}")

    @property
    def available_tools(self) -> list[ToolDef]:
        return list(self._tools.values())

    # ── Main Entry Point ───────────────────────────────────────────────────

    async def run_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        memories: list[Memory] | None = None,
        llm_override: "LLMClient | None" = None,
    ) -> AsyncIterator[TurnEvent]:
        """Execute one conversational turn. Yields TurnEvents.

        This is the ReAct agent loop:
        1. Build context (system + memories + history + user message)
        2. Call LLM
        3. If LLM wants tools → execute tools → feed results back → go to 2
        4. If LLM gives final response → yield it → done

        Args:
            llm_override: Optional per-call LLM client (for per-channel provider switching).
                          If None, uses the engine's default self._llm.
        """
        llm = llm_override or self._llm
        self._active_provider = llm.provider  # Used by _should_reflect
        # Ensure session exists — preserve the requested session_id
        session = self._state_store.get_session(session_id)
        if not session:
            session = self._state_store.create_session(user_id, session_id=session_id)
            session_id = session.session_id

        # Save user turn
        self._state_store.add_turn(session_id, "user", user_message)

        # Retrieve relevant memories (Phase 3)
        if memories is None and self._memory_manager:
            memories = self._memory_manager.retrieve_relevant(user_id, user_message)
            if memories:
                log.info(f"Injecting {len(memories)} memories into context")

        # Compute tool definitions FIRST — needed for context budgeting
        tool_defs = None
        if self._tools and llm.capabilities.tool_use:
            tool_defs = [t.to_openai_dict() for t in self._tools.values()]

        # Derive appropriate history limit from model context window
        from airrag.conversation.context import derive_max_turns, estimate_tool_tokens
        tool_tokens = estimate_tool_tokens(tool_defs)
        effective_max_turns = derive_max_turns(
            max_context_tokens=llm.capabilities.max_context,
            system_prompt_tokens=1200,  # estimate, refined in build_context
            tool_tokens=tool_tokens,
            generation_reserve=self._config.conversation.generation_reserve,
            configured_max=self._config.conversation.max_history_turns,
        )

        # Load recent history with derived limit
        history = self._state_store.get_recent_turns(
            session_id, max_turns=effective_max_turns
        )
        if history and history[-1].role == "user" and history[-1].content == user_message:
            history = history[:-1]

        # Download-intent gate: when the user clearly asks for a file, force the
        # document_lookup tool and aggressively truncate history. Long sessions
        # accumulate "assistant wrote metadata text" patterns that cause Claude to
        # skip the tool call; forcing removes that failure mode deterministically.
        forced_tool_choice = None
        if (
            is_download_intent(user_message)
            and "document_lookup" in self._tools
            and llm.provider in _TOOL_FORCE_PROVIDERS
        ):
            forced_tool_choice = {"type": "tool", "name": "document_lookup"}
            if len(history) > 2:
                history = history[-2:]
            log.info(
                f"Download intent detected — forcing document_lookup "
                f"(history truncated to {len(history)} turns)"
            )

        # Build context with tool-aware budgeting
        tool_info = [(t.name, t.description.split(".")[0]) for t in self._tools.values()]
        messages = build_context(
            config=self._config.conversation,
            history_turns=history,
            user_message=user_message,
            memories=memories,
            max_context_tokens=llm.capabilities.max_context,
            tool_names_and_descriptions=tool_info,
            tool_tokens=tool_tokens,
            generation_reserve=self._config.conversation.generation_reserve,
            provider=llm.provider,
        )

        # ReAct loop
        max_iterations = max(1, self._config.conversation.max_agent_iterations)
        final_response = ""
        response = None
        collected_sources: list[str] = []  # Sources from RAG tool results
        collected_downloads: list[str] = []  # [DOWNLOAD:] paths from tool results

        for iteration in range(max_iterations):
            log.info(f"Agent iteration {iteration + 1}/{max_iterations} — sending {len(messages)} messages to LLM")

            # Force tool only on the first iteration. Subsequent iterations feed
            # tool results back and need the LLM free to generate the final reply.
            iter_tool_choice = forced_tool_choice if iteration == 0 else None
            response = await llm.chat(messages, tools=tool_defs, tool_choice=iter_tool_choice)

            log.info(
                f"LLM response: {response.prompt_tokens}pt/{response.completion_tokens}ct, "
                f"tool_calls={len(response.tool_calls) if response.tool_calls else 0}, "
                f"content_len={len(response.content) if response.content else 0}"
            )

            if response.tool_calls:
                # LLM wants to use tools
                for tc in response.tool_calls:
                    log.info(f"Tool call: {tc.name}({json.dumps(tc.arguments)[:120]})")
                yield TurnEvent(type=EventType.TOOL_CALL, data=[
                    {"name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls
                ])

                # Add assistant message with tool calls
                messages.append(Message(
                    role=Role.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls,
                ))

                # Execute each tool
                for tc in response.tool_calls:
                    result = await self._execute_tool(tc, user_id)
                    yield TurnEvent(type=EventType.TOOL_RESULT, data={
                        "tool": tc.name, "result": result[:500]  # truncate for event
                    })
                    messages.append(Message(
                        role=Role.TOOL,
                        content=result,
                        tool_call_id=tc.id,
                    ))
                    # Capture sources from RAG tool results
                    if tc.name in ("rag_search", "analyze_data"):
                        sources = self._extract_sources(result)
                        if sources:
                            collected_sources.append(sources)
                    # Capture download markers from any tool result
                    downloads = self._extract_downloads(result)
                    if downloads:
                        collected_downloads.extend(downloads)
            else:
                # Final response — self-reflection check
                final_response = response.content
                if self._should_reflect(final_response, iteration):
                    reflection = self._build_reflection_prompt(user_message, final_response)
                    messages.append(Message(role=Role.ASSISTANT, content=final_response))
                    messages.append(Message(role=Role.USER, content=reflection))
                    log.info("Self-reflection triggered — checking answer quality")
                    continue  # Loop back for a refined answer

                # Deterministic post-processing: inject sources and downloads
                final_response = self._ensure_sources(final_response, collected_sources)
                final_response = self._ensure_downloads(final_response, collected_downloads)
                final_response = self._strip_uncertain_tag(final_response)
                yield TurnEvent(type=EventType.RESPONSE, data=final_response)
                break
        else:
            # Max iterations reached
            if not final_response:
                final_response = (response.content if response else "") or "I've reached my reasoning limit for this query. Here's what I found so far."
            final_response = self._ensure_sources(final_response, collected_sources)
            final_response = self._ensure_downloads(final_response, collected_downloads)
            final_response = self._strip_uncertain_tag(final_response)
            yield TurnEvent(type=EventType.RESPONSE, data=final_response)

        # Save assistant response
        self._state_store.add_turn(
            session_id, "assistant", final_response,
            token_count=response.prompt_tokens + response.completion_tokens,
        )

        # Auto-generate session title from first message
        if not session.title and user_message:
            title = user_message[:80].strip()
            if len(user_message) > 80:
                title += "..."
            self._state_store.update_session_title(session_id, title)

        # Background memory extraction (Phase 3)
        if self._memory_manager:
            task = asyncio.create_task(
                self._memory_manager.maybe_extract_memories(session_id, user_id)
            )
            task.add_done_callback(self._on_memory_task_done)

    async def run_turn_stream(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        memories: list[Memory] | None = None,
        llm_override: "LLMClient | None" = None,
    ) -> AsyncIterator[TurnEvent]:
        """Streaming variant: yields TOKEN events as they arrive from the LLM.

        Uses ``chat_stream_full`` which streams content tokens *and* captures
        tool-call deltas in a single pass — no separate probe call needed.
        This gives true TTFT (time-to-first-token) for the final answer.
        """
        from airrag.types import LLMResponse

        llm = llm_override or self._llm

        session = self._state_store.get_session(session_id)
        if not session:
            session = self._state_store.create_session(user_id, session_id=session_id)
            session_id = session.session_id

        self._state_store.add_turn(session_id, "user", user_message)

        # Retrieve relevant memories (Phase 3)
        if memories is None and self._memory_manager:
            memories = self._memory_manager.retrieve_relevant(user_id, user_message)
            if memories:
                log.info(f"Injecting {len(memories)} memories into context")

        # Compute tool definitions FIRST — needed for context budgeting
        tool_defs = None
        if self._tools and llm.capabilities.tool_use:
            tool_defs = [t.to_openai_dict() for t in self._tools.values()]

        # Derive appropriate history limit from model context window
        from airrag.conversation.context import derive_max_turns, estimate_tool_tokens
        tool_tokens = estimate_tool_tokens(tool_defs)
        effective_max_turns = derive_max_turns(
            max_context_tokens=llm.capabilities.max_context,
            system_prompt_tokens=1200,  # estimate, refined in build_context
            tool_tokens=tool_tokens,
            generation_reserve=self._config.conversation.generation_reserve,
            configured_max=self._config.conversation.max_history_turns,
        )

        # Load recent history with derived limit
        history = self._state_store.get_recent_turns(
            session_id, max_turns=effective_max_turns
        )
        if history and history[-1].role == "user" and history[-1].content == user_message:
            history = history[:-1]

        # Download-intent gate (same logic as run_turn — keep parity).
        forced_tool_choice = None
        if (
            is_download_intent(user_message)
            and "document_lookup" in self._tools
            and llm.provider in _TOOL_FORCE_PROVIDERS
        ):
            forced_tool_choice = {"type": "tool", "name": "document_lookup"}
            if len(history) > 2:
                history = history[-2:]
            log.info(
                f"[stream] Download intent detected — forcing document_lookup "
                f"(history truncated to {len(history)} turns)"
            )

        # Build context with tool-aware budgeting
        tool_info = [(t.name, t.description.split(".")[0]) for t in self._tools.values()]
        messages = build_context(
            config=self._config.conversation,
            history_turns=history,
            user_message=user_message,
            memories=memories,
            max_context_tokens=llm.capabilities.max_context,
            tool_names_and_descriptions=tool_info,
            tool_tokens=tool_tokens,
            generation_reserve=self._config.conversation.generation_reserve,
            provider=llm.provider,
        )

        max_iterations = max(1, self._config.conversation.max_agent_iterations)
        final_response = ""
        response = None
        collected_sources: list[str] = []
        collected_downloads: list[str] = []

        for iteration in range(max_iterations):
            # After tools have returned results, the next LLM call almost
            # always produces the final text answer.  Stream that call so
            # the user sees tokens immediately (TTFT).
            #
            # For the *first* call (no tool results yet) we use a reliable
            # non-streaming probe — some backends (Ollama with small models)
            # don't handle streaming + tool-call detection correctly.
            has_tool_results = any(
                m.role == Role.TOOL for m in messages
            )

            if has_tool_results:
                # ── STREAMING path: final answer after tool results ──
                log.info(
                    f"[stream] Agent iteration {iteration + 1}/{max_iterations} "
                    f"— streaming final answer ({len(messages)} messages)"
                )
                response = None
                async for item in llm.chat_stream_full(
                    messages, tools=tool_defs,
                ):
                    if isinstance(item, str):
                        yield TurnEvent(type=EventType.TOKEN, data=item)
                    elif isinstance(item, LLMResponse):
                        response = item

                if response is None:
                    yield TurnEvent(
                        type=EventType.ERROR, data="No response from LLM",
                    )
                    break

                log.info(
                    f"[stream] LLM done: tool_calls={len(response.tool_calls)}, "
                    f"content_len={len(response.content)}"
                )

                # Model might call more tools (multi-hop) — handle it
                if response.tool_calls:
                    yield TurnEvent(type=EventType.TOOL_CALL, data=[
                        {"name": tc.name, "arguments": tc.arguments}
                        for tc in response.tool_calls
                    ])
                    messages.append(Message(
                        role=Role.ASSISTANT,
                        content=response.content,
                        tool_calls=response.tool_calls,
                    ))
                    for tc in response.tool_calls:
                        result = await self._execute_tool(tc, user_id)
                        yield TurnEvent(type=EventType.TOOL_RESULT, data={
                            "tool": tc.name, "result": result[:500],
                        })
                        messages.append(Message(
                            role=Role.TOOL,
                            content=result,
                            tool_call_id=tc.id,
                        ))
                        if tc.name in ("rag_search", "analyze_data"):
                            sources = self._extract_sources(result)
                            if sources:
                                collected_sources.append(sources)
                        downloads = self._extract_downloads(result)
                        if downloads:
                            collected_downloads.extend(downloads)
                    continue  # loop back for another iteration

                final_response = response.content or ""

                # Deterministic post-processing: inject sources and downloads
                with_sources = self._ensure_sources(
                    final_response, collected_sources,
                )
                if with_sources != final_response:
                    extra = with_sources[len(final_response):]
                    yield TurnEvent(type=EventType.TOKEN, data=extra)
                    final_response = with_sources

                with_downloads = self._ensure_downloads(
                    final_response, collected_downloads,
                )
                if with_downloads != final_response:
                    extra = with_downloads[len(final_response):]
                    yield TurnEvent(type=EventType.TOKEN, data=extra)
                    final_response = with_downloads

                final_response = self._strip_uncertain_tag(final_response)
                yield TurnEvent(
                    type=EventType.RESPONSE, data=final_response,
                )
                break

            # ── NON-STREAMING probe: check for tool calls ──
            log.info(
                f"[stream] Agent iteration {iteration + 1}/{max_iterations} "
                f"— probing for tool calls ({len(messages)} messages)"
            )
            # Force document_lookup on the first iteration when the user clearly
            # asked for a file. Subsequent iterations need free generation.
            iter_tool_choice = forced_tool_choice if iteration == 0 else None
            response = await llm.chat(messages, tools=tool_defs, tool_choice=iter_tool_choice)

            log.info(
                f"[stream] LLM probe: tool_calls={len(response.tool_calls)}, "
                f"content_len={len(response.content)}"
            )

            if response.tool_calls:
                yield TurnEvent(type=EventType.TOOL_CALL, data=[
                    {"name": tc.name, "arguments": tc.arguments}
                    for tc in response.tool_calls
                ])

                messages.append(Message(
                    role=Role.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls,
                ))

                for tc in response.tool_calls:
                    result = await self._execute_tool(tc, user_id)
                    yield TurnEvent(type=EventType.TOOL_RESULT, data={
                        "tool": tc.name, "result": result[:500],
                    })
                    messages.append(Message(
                        role=Role.TOOL,
                        content=result,
                        tool_call_id=tc.id,
                    ))
                    if tc.name in ("rag_search", "analyze_data"):
                        sources = self._extract_sources(result)
                        if sources:
                            collected_sources.append(sources)
                    downloads = self._extract_downloads(result)
                    if downloads:
                        collected_downloads.extend(downloads)
                continue  # loop back — next iteration will stream

            # ── No tool calls on first probe → final answer (no stream) ──
            final_response = response.content or ""
            final_response = self._ensure_sources(
                final_response, collected_sources,
            )
            final_response = self._ensure_downloads(
                final_response, collected_downloads,
            )
            final_response = self._strip_uncertain_tag(final_response)
            yield TurnEvent(type=EventType.RESPONSE, data=final_response)
            break
        else:
            # Max iterations reached
            if not final_response:
                final_response = (
                    (response.content if response else "")
                    or "Reached reasoning limit."
                )
            final_response = self._ensure_sources(
                final_response, collected_sources,
            )
            final_response = self._ensure_downloads(
                final_response, collected_downloads,
            )
            final_response = self._strip_uncertain_tag(final_response)
            yield TurnEvent(type=EventType.RESPONSE, data=final_response)

        # Persist
        token_count = 0
        if response is not None:
            token_count = (response.prompt_tokens or 0) + (response.completion_tokens or 0)
        self._state_store.add_turn(
            session_id, "assistant", final_response,
            token_count=token_count,
        )

        if not session.title and user_message:
            title = user_message[:80].strip()
            if len(user_message) > 80:
                title += "..."
            self._state_store.update_session_title(session_id, title)

        # Background memory extraction (Phase 3)
        if self._memory_manager:
            task = asyncio.create_task(
                self._memory_manager.maybe_extract_memories(session_id, user_id)
            )
            task.add_done_callback(self._on_memory_task_done)

    # ── Self-Reflection ─────────────────────────────────────────────────────

    # Structured uncertainty tag (language-agnostic, set via system prompt)
    _UNCERTAIN_TAG = "[UNCERTAIN]"

    @staticmethod
    def _strip_uncertain_tag(text: str) -> str:
        """Remove [UNCERTAIN] tag from response before showing to user."""
        return text.replace("[UNCERTAIN]", "").strip()

    # Fallback English markers (for models that don't follow the tag instruction)
    _UNCERTAINTY_MARKERS = (
        "i'm not sure", "i don't have", "i couldn't find",
        "no relevant information", "i don't know",
        "i cannot determine", "unclear", "not enough information",
        "i wasn't able to find",
    )

    def _should_reflect(self, response: str, iteration: int) -> bool:
        """Check if the response should trigger self-reflection.

        Only reflects once (on iteration 0 after first tool use or direct answer)
        to avoid infinite loops. Triggers when the response shows uncertainty
        via the [UNCERTAIN] tag or fallback English markers.

        Disabled for local/ollama providers where the 60-90s extra LLM call
        cost far outweighs the marginal quality gain from a small model.
        Also skipped when the response already contains [DOWNLOAD:] markers,
        as file delivery succeeded and reflection would corrupt the query.
        """
        if iteration > 0:
            return False  # Only reflect once

        # Skip reflection for slow local providers — cost/benefit is inverted
        # Uses _active_provider set by run_turn to respect per-channel llm_override
        provider = getattr(self, "_active_provider", None) or self._llm.provider
        if provider in ("ollama", "local"):
            return False

        if not response or len(response.strip()) < 20:
            return False  # Nothing meaningful to reflect on

        # Skip if response already contains a successful download marker
        if "[DOWNLOAD:" in response:
            return False

        # Check structured tag first (language-agnostic)
        if self._UNCERTAIN_TAG in response:
            return True

        # Fallback: English markers
        response_lower = response.lower()
        for marker in self._UNCERTAINTY_MARKERS:
            if marker in response_lower:
                return True

        return False

    @staticmethod
    def _build_reflection_prompt(user_question: str, initial_answer: str) -> str:
        """Build a reflection prompt that asks the agent to improve its answer."""
        # Use f-string instead of .format() to avoid KeyError on user input
        # containing curly braces (e.g., "What is {key} in the config?")
        q = user_question[:200]
        return (
            f"**Self-check:** Review your answer above. "
            f"The user asked: \"{q}\"\n\n"
            f"If this is a question about the organization's documents or knowledge base, "
            f"try searching again with different keywords or a rephrased query. "
            f"If this is a general knowledge question, do your best to answer from your "
            f"own knowledge. If you truly cannot find or provide the information, "
            f"say so clearly."
        )

    @staticmethod
    def _on_memory_task_done(task: asyncio.Task) -> None:
        """Log exceptions from background memory extraction tasks."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            log.error(f"Background memory extraction failed: {exc}", exc_info=exc)

    # ── Citation Extraction ────────────────────────────────────────────────

    _SOURCES_PATTERN = re.compile(
        r"(\*\*Sources:\*\*.*)",
        re.DOTALL,
    )

    # Pattern to parse a plain citation line like: [1] test.pdf — p.5 — "Chapter 1"
    _REF_LINE_PATTERN = re.compile(
        r"^\[(\d+)\]\s+(.+?)(?:\s+—\s+p\.(\d+))?(?:\s+—\s+(.*))?$"
    )

    @classmethod
    def _extract_sources(cls, tool_result: str) -> str:
        """Extract the **Sources:** block from a RAG tool result."""
        match = cls._SOURCES_PATTERN.search(tool_result)
        return match.group(1).strip() if match else ""

    def _ensure_sources(self, response: str, collected_sources: list[str]) -> str:
        """Append sources to the response if the LLM didn't include them.

        When a knowledge_store is available, citation lines become clickable
        markdown links that open the document (PDFs open at the exact page).
        """
        if not collected_sources:
            return response

        # Check if the LLM already included a sources/references section
        response_lower = response.lower()
        has_sources = (
            "**sources:**" in response_lower
            or "**references:**" in response_lower
        )

        if has_sources:
            # Even if LLM included sources, make them clickable
            return self._make_sources_clickable(response)

        # Merge all collected source blocks (dedup by reference line)
        seen_refs = set()
        merged_lines = ["**Sources:**"]
        for block in collected_sources:
            for line in block.splitlines():
                line_stripped = line.strip()
                if line_stripped.startswith("[") and line_stripped not in seen_refs:
                    seen_refs.add(line_stripped)
                    clickable = self._make_ref_clickable(line_stripped)
                    merged_lines.append(f"  {clickable}")

        if len(merged_lines) <= 1:
            return response  # No actual references found

        sources_section = "\n".join(merged_lines)
        return f"{response.rstrip()}\n\n---\n\n{sources_section}"

    # ── Download Marker Extraction ───────────────────────────────────────

    _DOWNLOAD_RE = re.compile(r"\[DOWNLOAD:([^\]]+)\]")

    @classmethod
    def _extract_downloads(cls, tool_result: str) -> list[str]:
        """Extract [DOWNLOAD:path] markers from a tool result."""
        return cls._DOWNLOAD_RE.findall(tool_result)

    def _sanitize_downloads(self, response: str, collected_downloads: list[str]) -> str:
        """Remove hallucinated [DOWNLOAD:] markers from LLM response.

        Only markers whose paths appear in collected_downloads (from actual tool
        results) are kept. This prevents path injection via LLM hallucination.
        """
        allowed = set(collected_downloads)
        def _replace(match: re.Match) -> str:
            path = match.group(1)
            return match.group(0) if path in allowed else ""
        return self._DOWNLOAD_RE.sub(_replace, response)

    def _ensure_downloads(self, response: str, collected_downloads: list[str]) -> str:
        """Append download markers to response if the LLM omitted them.

        Mirrors _ensure_sources: the engine captures [DOWNLOAD:] markers from
        tool results and injects them deterministically, so file delivery does
        not depend on the LLM echoing markers verbatim.
        """
        # First, strip any hallucinated markers (security)
        response = self._sanitize_downloads(response, collected_downloads)

        if not collected_downloads:
            return response

        # Check which markers already exist in the (sanitized) response
        existing = set(self._DOWNLOAD_RE.findall(response))
        missing = [d for d in collected_downloads if d not in existing]

        if not missing:
            return response

        # Append missing download markers (invisible to user, parsed by channel adapter)
        markers = "\n".join(f"[DOWNLOAD:{path}]" for path in missing)
        return f"{response.rstrip()}\n\n{markers}"

    def _make_ref_clickable(self, ref_line: str) -> str:
        """Convert a single plain citation line into a clickable markdown link.

        Input:  [1] test.pdf — p.5 — "Chapter 1"
        Output: [[1] test.pdf — p.5 — "Chapter 1"](/file=data/documents/test.pdf#page=5)
        """
        if not self._knowledge_store:
            return ref_line

        match = self._REF_LINE_PATTERN.match(ref_line)
        if not match:
            return ref_line

        filename = match.group(2).strip()
        page_str = match.group(3)  # may be None

        # Look up the archived file path
        file_path = self._knowledge_store.get_document_path(filename)
        if not file_path or not Path(file_path).exists():
            return ref_line

        # Build Gradio file URL
        # Gradio 6.x serves files via /gradio_api/file=<absolute_path>
        # Use forward slashes — backslashes break markdown links and URLs
        # URL-encode to handle spaces in filenames/paths
        from urllib.parse import quote
        abs_path = str(Path(file_path).resolve()).replace("\\", "/")
        encoded_path = quote(abs_path, safe="/:")
        file_url = f"/gradio_api/file={encoded_path}"

        # Add page anchor for PDFs
        if page_str and filename.lower().endswith(".pdf"):
            file_url = f"{file_url}#page={page_str}"

        # Escape inner brackets for safe markdown rendering
        label = ref_line.replace("[", r"\[").replace("]", r"\]")
        return f"[{label}]({file_url})"

    def _make_sources_clickable(self, response: str) -> str:
        """Find the **Sources:** section in the LLM response and make refs clickable."""
        if not self._knowledge_store:
            return response

        match = self._SOURCES_PATTERN.search(response)
        if not match:
            return response

        sources_block = match.group(1)
        lines = sources_block.splitlines()
        new_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[") and "(" not in stripped:
                # Plain reference line — make clickable
                clickable = self._make_ref_clickable(stripped)
                new_lines.append(f"  {clickable}")
            else:
                new_lines.append(line)

        new_sources = "\n".join(new_lines)
        return response[:match.start(1)] + new_sources

    # ── Tool Execution ─────────────────────────────────────────────────────

    async def _execute_tool(self, tool_call: ToolCall, user_id: str) -> str:
        """Execute a tool call and return its result as a string.

        Args:
            tool_call: The tool call to execute.
            user_id: The requesting user's ID, passed explicitly to avoid
                     race conditions on the shared engine singleton.
        """
        import time
        tool = self._tools.get(tool_call.name)
        if not tool:
            log.warning(f"Unknown tool requested: '{tool_call.name}'")
            return f"Error: Unknown tool '{tool_call.name}'"

        try:
            t0 = time.perf_counter()
            # Inject context kwargs (e.g. _user_id) so tools can access per-request state
            kwargs = dict(tool_call.arguments)
            kwargs["_user_id"] = user_id
            result = await tool.handler(**kwargs)
            elapsed = time.perf_counter() - t0
            result_str = str(result)
            log.info(
                f"Tool '{tool_call.name}' completed in {elapsed:.2f}s, "
                f"result_len={len(result_str)}"
            )
            return result_str
        except Exception as e:
            log.error(f"Tool '{tool_call.name}' failed: {e}", exc_info=True)
            return f"Error executing {tool_call.name}: {str(e)}"
