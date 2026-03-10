"""Tests for ConversationEngine: agent loop, tool execution, self-reflection."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ConversationEngine, EventType, ToolDef, TurnEvent
from airrag.llm.client import ProviderCapabilities
from airrag.store.state_store import StateStore
from airrag.types import LLMResponse, Memory, Session, ToolCall, Turn


@pytest.fixture
def engine_deps(tmp_path):
    """Create engine dependencies with mocked LLM."""
    config = AirRAGConfig.default()
    state_store = StateStore(str(tmp_path / "state.db"))
    state_store.connect()

    llm = AsyncMock()
    llm.capabilities = ProviderCapabilities(
        tool_use=True, vision=False, streaming=True,
        max_context=128000, json_mode=True,
    )

    return config, llm, state_store


@pytest.fixture
def engine(engine_deps):
    config, llm, state_store = engine_deps
    e = ConversationEngine(config, llm, state_store)
    return e, llm, state_store


class TestEngineSetup:
    def test_create_engine(self, engine):
        e, _, _ = engine
        assert e.available_tools == []

    def test_register_tool(self, engine):
        e, _, _ = engine

        async def dummy_handler(**kwargs):
            return "result"

        tool = ToolDef(
            name="test_tool",
            description="Test tool",
            parameters={"type": "object", "properties": {}},
            handler=dummy_handler,
        )
        e.register_tool(tool)
        assert len(e.available_tools) == 1
        assert e.available_tools[0].name == "test_tool"


class TestRunTurn:
    @pytest.mark.asyncio
    async def test_simple_response(self, engine):
        e, llm, state_store = engine
        llm.chat.return_value = LLMResponse(
            content="Hello!", prompt_tokens=10, completion_tokens=5,
        )

        session = state_store.create_session("user1")
        events = []
        async for event in e.run_turn(session.session_id, "user1", "Hi"):
            events.append(event)

        assert len(events) == 1
        assert events[0].type == EventType.RESPONSE
        assert events[0].data == "Hello!"

    @pytest.mark.asyncio
    async def test_creates_session_if_missing(self, engine):
        e, llm, state_store = engine
        llm.chat.return_value = LLMResponse(content="Hi!")

        events = []
        async for event in e.run_turn("nonexistent_session", "user1", "Hi"):
            events.append(event)

        assert len(events) == 1
        assert events[0].type == EventType.RESPONSE

    @pytest.mark.asyncio
    async def test_tool_call_and_response(self, engine):
        e, llm, state_store = engine

        # First call: LLM wants to call a tool
        tool_response = LLMResponse(
            content="",
            tool_calls=[ToolCall(id="call_1", name="test_tool", arguments={"query": "test"})],
            finish_reason="tool_calls",
        )
        # Second call: LLM gives final answer
        final_response = LLMResponse(content="Based on the results...")

        llm.chat.side_effect = [tool_response, final_response]

        async def tool_handler(**kwargs):
            return "tool result"

        tool = ToolDef(
            name="test_tool",
            description="test",
            parameters={"type": "object", "properties": {}},
            handler=tool_handler,
        )
        e.register_tool(tool)

        session = state_store.create_session("user1")
        events = []
        async for event in e.run_turn(session.session_id, "user1", "Test"):
            events.append(event)

        event_types = [ev.type for ev in events]
        assert EventType.TOOL_CALL in event_types
        assert EventType.TOOL_RESULT in event_types
        assert EventType.RESPONSE in event_types

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self, engine):
        e, llm, state_store = engine

        tool_response = LLMResponse(
            content="",
            tool_calls=[ToolCall(id="call_1", name="nonexistent_tool", arguments={})],
            finish_reason="tool_calls",
        )
        final_response = LLMResponse(content="Sorry, tool failed.")
        llm.chat.side_effect = [tool_response, final_response]

        session = state_store.create_session("user1")
        events = []
        async for event in e.run_turn(session.session_id, "user1", "Test"):
            events.append(event)

        tool_results = [ev for ev in events if ev.type == EventType.TOOL_RESULT]
        assert any("Unknown tool" in ev.data["result"] for ev in tool_results)

    @pytest.mark.asyncio
    async def test_tool_handler_exception(self, engine):
        e, llm, state_store = engine

        async def failing_handler(**kwargs):
            raise RuntimeError("Database connection lost")

        tool = ToolDef(
            name="broken_tool",
            description="fails",
            parameters={"type": "object", "properties": {}},
            handler=failing_handler,
        )
        e.register_tool(tool)

        tool_response = LLMResponse(
            content="",
            tool_calls=[ToolCall(id="call_1", name="broken_tool", arguments={})],
            finish_reason="tool_calls",
        )
        final_response = LLMResponse(content="Tool failed, but I'll try to help.")
        llm.chat.side_effect = [tool_response, final_response]

        session = state_store.create_session("user1")
        events = []
        async for event in e.run_turn(session.session_id, "user1", "Test"):
            events.append(event)

        tool_results = [ev for ev in events if ev.type == EventType.TOOL_RESULT]
        assert any("Error executing" in ev.data["result"] for ev in tool_results)
        # Should still get a final response
        assert any(ev.type == EventType.RESPONSE for ev in events)

    @pytest.mark.asyncio
    async def test_max_iterations_limit(self, engine):
        """Engine should stop after max_agent_iterations even if LLM keeps calling tools."""
        e, llm, state_store = engine
        e._config.conversation.max_agent_iterations = 3

        # LLM always wants to call tools — never gives final answer
        tool_response = LLMResponse(
            content="still thinking",
            tool_calls=[ToolCall(id="call_1", name="test_tool", arguments={})],
            finish_reason="tool_calls",
        )

        async def tool_handler(**kwargs):
            return "result"

        tool = ToolDef(name="test_tool", description="", parameters={}, handler=tool_handler)
        e.register_tool(tool)

        llm.chat.return_value = tool_response

        session = state_store.create_session("user1")
        events = []
        async for event in e.run_turn(session.session_id, "user1", "Loop test"):
            events.append(event)

        # Should eventually yield a RESPONSE even if max iterations hit
        assert any(ev.type == EventType.RESPONSE for ev in events)
        # Should have called LLM exactly max_iterations times
        assert llm.chat.call_count == 3

    @pytest.mark.asyncio
    async def test_empty_history_no_crash(self, engine):
        """The history[-1] crash fix — empty history should work fine."""
        e, llm, state_store = engine
        llm.chat.return_value = LLMResponse(content="Response")

        session = state_store.create_session("user1")
        # Don't add any turns — history will be empty
        events = []
        async for event in e.run_turn(session.session_id, "user1", "First message"):
            events.append(event)

        assert len(events) == 1
        assert events[0].type == EventType.RESPONSE

    @pytest.mark.asyncio
    async def test_session_title_auto_generated(self, engine):
        e, llm, state_store = engine
        llm.chat.return_value = LLMResponse(content="Response")

        session = state_store.create_session("user1")
        assert session.title == ""

        events = []
        async for event in e.run_turn(session.session_id, "user1", "What is ML?"):
            events.append(event)

        updated = state_store.get_session(session.session_id)
        assert updated.title == "What is ML?"


class TestSelfReflection:
    def test_should_reflect_on_uncertainty(self, engine):
        e, _, _ = engine
        assert e._should_reflect("I'm not sure about that.", 0) is True
        assert e._should_reflect("I couldn't find relevant information.", 0) is True
        assert e._should_reflect("No relevant information was found.", 0) is True

    def test_should_not_reflect_on_good_answer(self, engine):
        e, _, _ = engine
        assert e._should_reflect("Machine learning is a type of AI.", 0) is False

    def test_should_not_reflect_on_second_iteration(self, engine):
        e, _, _ = engine
        assert e._should_reflect("I'm not sure about that.", 1) is False

    def test_should_not_reflect_on_empty(self, engine):
        e, _, _ = engine
        assert e._should_reflect("", 0) is False
        assert e._should_reflect("   ", 0) is False

    def test_should_not_reflect_on_short_response(self, engine):
        e, _, _ = engine
        assert e._should_reflect("Not sure.", 0) is False  # <20 chars

    @pytest.mark.asyncio
    async def test_reflection_triggers_retry(self, engine):
        """When uncertain response detected, engine should retry."""
        e, llm, state_store = engine

        uncertain = LLMResponse(content="I couldn't find any relevant information about that.")
        confident = LLMResponse(content="Machine learning is a branch of AI that enables systems to learn from data.")

        llm.chat.side_effect = [uncertain, confident]

        session = state_store.create_session("user1")
        events = []
        async for event in e.run_turn(session.session_id, "user1", "What is ML?"):
            events.append(event)

        # Should have called LLM twice (original + reflection)
        assert llm.chat.call_count == 2
        # Final response should be the confident one
        assert events[-1].data == confident.content

    def test_build_reflection_prompt(self):
        prompt = ConversationEngine._build_reflection_prompt("What is ML?", "I don't know.")
        assert "What is ML?" in prompt
        assert "Self-check" in prompt
