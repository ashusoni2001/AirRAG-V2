"""Tests for all tool handlers: clarify, analyze, memory_recall."""

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from airrag.tools.clarify import create_clarify_tool
from airrag.tools.memory_recall import create_memory_recall_tool
from airrag.types import Memory


class TestClarifyTool:
    @pytest.fixture
    def tool(self):
        return create_clarify_tool()

    def test_tool_definition(self, tool):
        assert tool.name == "ask_clarification"
        assert "question" in tool.parameters["properties"]

    @pytest.mark.asyncio
    async def test_basic_question(self, tool):
        result = await tool.handler(question="Which model do you mean?")
        assert "Which model do you mean?" in result
        assert "clarification" in result.lower()

    @pytest.mark.asyncio
    async def test_with_options(self, tool):
        result = await tool.handler(
            question="Which one?",
            options=["ML model", "KORG Pa1000", "Something else"],
        )
        assert "1." in result
        assert "ML model" in result

    @pytest.mark.asyncio
    async def test_with_reason(self, tool):
        result = await tool.handler(
            question="What do you mean?",
            reason="The query is too vague",
        )
        assert "too vague" in result

    @pytest.mark.asyncio
    async def test_empty_options(self, tool):
        result = await tool.handler(question="What?", options=[])
        assert "Options" not in result


class TestMemoryRecallTool:
    @pytest.fixture
    def tool(self):
        mgr = MagicMock()
        mgr.retrieve_relevant.return_value = [
            Memory(memory_id=1, user_id="u1", fact="Likes Python", category="preference"),
            Memory(memory_id=2, user_id="u1", fact="Name is Ashu", category="entity"),
        ]
        return create_memory_recall_tool(mgr, "u1"), mgr

    def test_tool_definition(self, tool):
        t, _ = tool
        assert t.name == "memory_recall"

    @pytest.mark.asyncio
    async def test_returns_memories(self, tool):
        t, _ = tool
        result = await t.handler(query="programming")
        assert "Likes Python" in result
        assert "Name is Ashu" in result

    @pytest.mark.asyncio
    async def test_no_memories_found(self):
        mgr = MagicMock()
        mgr.retrieve_relevant.return_value = []
        tool = create_memory_recall_tool(mgr, "u1")
        result = await tool.handler(query="nonexistent")
        assert "No relevant memories" in result
