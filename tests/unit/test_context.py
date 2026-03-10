"""Tests for context window management."""

import pytest

from airrag.config import ConversationConfig
from airrag.conversation.context import build_context, _trim_to_budget
from airrag.types import Memory, Message, Role, Turn


class TestBuildContext:
    def test_basic_context(self):
        config = ConversationConfig()
        messages = build_context(config, [], "Hello!")
        # Should have system + user message
        assert len(messages) == 2
        assert messages[0].role == Role.SYSTEM
        assert messages[-1].role == Role.USER
        assert messages[-1].content == "Hello!"

    def test_context_with_history(self):
        config = ConversationConfig()
        history = [
            Turn(turn_id=1, session_id="s1", role="user", content="Previous question"),
            Turn(turn_id=2, session_id="s1", role="assistant", content="Previous answer"),
        ]
        messages = build_context(config, history, "New question")
        # system + 2 history + user
        assert len(messages) == 4
        assert messages[1].content == "Previous question"
        assert messages[2].content == "Previous answer"
        assert messages[3].content == "New question"

    def test_context_with_memories(self):
        config = ConversationConfig()
        memories = [
            Memory(memory_id=1, user_id="u1", fact="Likes Python", category="preference"),
        ]
        messages = build_context(config, [], "Hello!", memories=memories)
        # System prompt should contain memory info
        assert "Likes Python" in messages[0].content

    def test_custom_system_prompt(self):
        config = ConversationConfig(system_prompt="Custom prompt")
        messages = build_context(config, [], "Hi")
        assert "Custom prompt" in messages[0].content

    def test_empty_history(self):
        config = ConversationConfig()
        messages = build_context(config, [], "Hello")
        assert len(messages) == 2

    def test_invalid_role_in_turn(self):
        """Turn with invalid role should crash in _turns_to_messages."""
        config = ConversationConfig()
        history = [
            Turn(turn_id=1, session_id="s1", role="invalid_role", content="Bad turn"),
        ]
        with pytest.raises(ValueError):
            build_context(config, history, "Hello")


class TestTrimToBudget:
    def test_under_budget_no_trim(self):
        messages = [
            Message(role=Role.USER, content="Short message"),
        ]
        result = _trim_to_budget(messages, max_tokens=10000)
        assert len(result) == 1

    def test_over_budget_trims_oldest(self):
        messages = [
            Message(role=Role.USER, content="A" * 100),
            Message(role=Role.ASSISTANT, content="B" * 100),
            Message(role=Role.USER, content="C" * 100),
        ]
        # Each repeated-char string is ~13 tokens; budget of 25 forces trimming
        result = _trim_to_budget(messages, max_tokens=25)
        assert len(result) < 3
        # Should keep newest messages
        assert result[-1].content == "C" * 100

    def test_zero_budget_returns_empty(self):
        messages = [Message(role=Role.USER, content="test")]
        result = _trim_to_budget(messages, max_tokens=0)
        assert result == []

    def test_negative_budget_returns_empty(self):
        messages = [Message(role=Role.USER, content="test")]
        result = _trim_to_budget(messages, max_tokens=-100)
        assert result == []

    def test_empty_messages(self):
        result = _trim_to_budget([], max_tokens=10000)
        assert result == []
