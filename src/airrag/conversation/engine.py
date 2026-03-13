"""Conversation engine: ReAct agent loop with tool execution.

Phase 1: Simple chat loop (no tools).
Phase 2: Adds tool execution via ReAct pattern.
Phase 3: Adds memory injection and extraction.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator

from airrag.config import AirRAGConfig
from airrag.conversation.context import build_context
from airrag.conversation.memory import MemoryManager
from airrag.llm.client import LLMClient
from airrag.store.state_store import StateStore
from airrag.types import LLMResponse, Memory, Message, Role, ToolCall, Turn

log = logging.getLogger(__name__)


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
    ):
        self._config = config
        self._llm = llm
        self._state_store = state_store
        self._tools: dict[str, ToolDef] = {}
        self._memory_manager = memory_manager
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
    ) -> AsyncIterator[TurnEvent]:
        """Execute one conversational turn. Yields TurnEvents.

        This is the ReAct agent loop:
        1. Build context (system + memories + history + user message)
        2. Call LLM
        3. If LLM wants tools → execute tools → feed results back → go to 2
        4. If LLM gives final response → yield it → done
        """
        # Ensure session exists
        session = self._state_store.get_session(session_id)
        if not session:
            session = self._state_store.create_session(user_id)
            session_id = session.session_id

        # Store user_id for tool context injection (e.g. memory_recall)
        self._current_user_id = user_id

        # Save user turn
        self._state_store.add_turn(session_id, "user", user_message)

        # Retrieve relevant memories (Phase 3)
        if memories is None and self._memory_manager:
            memories = self._memory_manager.retrieve_relevant(user_id, user_message)
            if memories:
                log.info(f"Injecting {len(memories)} memories into context")

        # Load recent history (fetch one extra so we can drop the turn we just added)
        history = self._state_store.get_recent_turns(
            session_id, max_turns=self._config.conversation.max_history_turns
        )
        # Exclude the turn we just added at line 121 — it's always the last
        # chronological entry. We'll re-add it via build_context as the current
        # user message, so keeping it here would duplicate it.
        if history and history[-1].role == "user" and history[-1].content == user_message:
            history = history[:-1]

        # Build context
        messages = build_context(
            config=self._config.conversation,
            history_turns=history,
            user_message=user_message,
            memories=memories,
            max_context_tokens=self._llm.capabilities.max_context,
        )

        # Tool definitions for LLM
        tool_defs = None
        if self._tools and self._llm.capabilities.tool_use:
            tool_defs = [t.to_openai_dict() for t in self._tools.values()]

        # ReAct loop
        max_iterations = max(1, self._config.conversation.max_agent_iterations)
        final_response = ""
        response = None

        for iteration in range(max_iterations):
            log.info(f"Agent iteration {iteration + 1}/{max_iterations} — sending {len(messages)} messages to LLM")

            response = await self._llm.chat(messages, tools=tool_defs)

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
                    result = await self._execute_tool(tc)
                    yield TurnEvent(type=EventType.TOOL_RESULT, data={
                        "tool": tc.name, "result": result[:500]  # truncate for event
                    })
                    messages.append(Message(
                        role=Role.TOOL,
                        content=result,
                        tool_call_id=tc.id,
                    ))
            else:
                # Final response — self-reflection check
                final_response = response.content
                if self._should_reflect(final_response, iteration):
                    reflection = self._build_reflection_prompt(user_message, final_response)
                    messages.append(Message(role=Role.ASSISTANT, content=final_response))
                    messages.append(Message(role=Role.USER, content=reflection))
                    log.info("Self-reflection triggered — checking answer quality")
                    continue  # Loop back for a refined answer

                yield TurnEvent(type=EventType.RESPONSE, data=final_response)
                break
        else:
            # Max iterations reached
            if not final_response:
                final_response = (response.content if response else "") or "I've reached my reasoning limit for this query. Here's what I found so far."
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
    ) -> AsyncIterator[TurnEvent]:
        """Streaming variant: yields tokens as they arrive.

        For tool calls, falls back to non-streaming (tool calls can't be streamed).
        For final responses, streams tokens.
        """
        session = self._state_store.get_session(session_id)
        if not session:
            session = self._state_store.create_session(user_id)
            session_id = session.session_id

        self._current_user_id = user_id
        self._state_store.add_turn(session_id, "user", user_message)

        # Retrieve relevant memories (Phase 3)
        if memories is None and self._memory_manager:
            memories = self._memory_manager.retrieve_relevant(user_id, user_message)
            if memories:
                log.info(f"Injecting {len(memories)} memories into context")

        history = self._state_store.get_recent_turns(
            session_id, max_turns=self._config.conversation.max_history_turns
        )
        # Exclude the turn we just added — same logic as run_turn
        if history and history[-1].role == "user" and history[-1].content == user_message:
            history = history[:-1]

        messages = build_context(
            config=self._config.conversation,
            history_turns=history,
            user_message=user_message,
            memories=memories,
            max_context_tokens=self._llm.capabilities.max_context,
        )

        tool_defs = None
        if self._tools and self._llm.capabilities.tool_use:
            tool_defs = [t.to_openai_dict() for t in self._tools.values()]

        max_iterations = max(1, self._config.conversation.max_agent_iterations)
        final_response = ""
        response = None

        for iteration in range(max_iterations):
            if tool_defs:
                # Non-streaming call to check for tool use
                response = await self._llm.chat(messages, tools=tool_defs)

                if response.tool_calls:
                    yield TurnEvent(type=EventType.TOOL_CALL, data=[
                        {"name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls
                    ])

                    messages.append(Message(
                        role=Role.ASSISTANT,
                        content=response.content,
                        tool_calls=response.tool_calls,
                    ))

                    for tc in response.tool_calls:
                        result = await self._execute_tool(tc)
                        yield TurnEvent(type=EventType.TOOL_RESULT, data={
                            "tool": tc.name, "result": result[:500]
                        })
                        messages.append(Message(
                            role=Role.TOOL,
                            content=result,
                            tool_call_id=tc.id,
                        ))
                    continue

                # No tool calls — use the response we already have
                final_response = response.content or ""
                yield TurnEvent(type=EventType.RESPONSE, data=final_response)
                break
            else:
                # No tools defined — stream directly (no probe call needed)
                collected = []
                async for token in self._llm.chat_stream(messages):
                    collected.append(token)
                    yield TurnEvent(type=EventType.TOKEN, data=token)

                final_response = "".join(collected)
                yield TurnEvent(type=EventType.RESPONSE, data=final_response)
                break
        else:
            if not final_response:
                final_response = (response.content if response else "") or "Reached reasoning limit."
                yield TurnEvent(type=EventType.RESPONSE, data=final_response)

        self._state_store.add_turn(session_id, "assistant", final_response)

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
        or is very short despite a substantive query.
        """
        if iteration > 0:
            return False  # Only reflect once

        if not response or len(response.strip()) < 20:
            return False  # Nothing meaningful to reflect on

        response_lower = response.lower()
        for marker in self._UNCERTAINTY_MARKERS:
            if marker in response_lower:
                return True

        return False

    @staticmethod
    def _build_reflection_prompt(user_question: str, initial_answer: str) -> str:
        """Build a reflection prompt that asks the agent to improve its answer."""
        return (
            "**Self-check:** Review your answer above. "
            "The user asked: \"{}\"\n\n"
            "Is your answer complete and accurate? If not, try searching again "
            "with different keywords or a rephrased query. If you truly cannot find "
            "the information, say so clearly and suggest what the user could try."
        ).format(user_question[:200])

    @staticmethod
    def _on_memory_task_done(task: asyncio.Task) -> None:
        """Log exceptions from background memory extraction tasks."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            log.error(f"Background memory extraction failed: {exc}", exc_info=exc)

    # ── Tool Execution ─────────────────────────────────────────────────────

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        """Execute a tool call and return its result as a string."""
        import time
        tool = self._tools.get(tool_call.name)
        if not tool:
            log.warning(f"Unknown tool requested: '{tool_call.name}'")
            return f"Error: Unknown tool '{tool_call.name}'"

        try:
            t0 = time.perf_counter()
            # Inject context kwargs (e.g. _user_id) so tools can access per-request state
            kwargs = dict(tool_call.arguments)
            if hasattr(self, "_current_user_id"):
                kwargs["_user_id"] = self._current_user_id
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
