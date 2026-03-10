"""Tests for core data types."""

import json

import pytest

from airrag.types import (
    Chunk,
    LLMResponse,
    Memory,
    Message,
    Role,
    Session,
    ToolCall,
    Turn,
)


class TestMessage:
    def test_to_openai_dict_basic(self):
        msg = Message(role=Role.USER, content="Hello")
        d = msg.to_openai_dict()
        assert d["role"] == "user"
        assert d["content"] == "Hello"
        assert "tool_calls" not in d
        assert "tool_call_id" not in d

    def test_to_openai_dict_with_tool_calls(self):
        tc = ToolCall(id="call_1", name="search", arguments={"query": "test"})
        msg = Message(role=Role.ASSISTANT, content="", tool_calls=[tc])
        d = msg.to_openai_dict()
        assert len(d["tool_calls"]) == 1
        assert d["tool_calls"][0]["id"] == "call_1"
        assert d["tool_calls"][0]["function"]["name"] == "search"
        # Arguments should be JSON string
        assert json.loads(d["tool_calls"][0]["function"]["arguments"]) == {"query": "test"}

    def test_to_openai_dict_tool_response(self):
        msg = Message(role=Role.TOOL, content="result data", tool_call_id="call_1")
        d = msg.to_openai_dict()
        assert d["role"] == "tool"
        assert d["tool_call_id"] == "call_1"

    def test_to_openai_dict_system(self):
        msg = Message(role=Role.SYSTEM, content="You are helpful.")
        d = msg.to_openai_dict()
        assert d["role"] == "system"

    def test_to_openai_dict_empty_content(self):
        msg = Message(role=Role.ASSISTANT, content="")
        d = msg.to_openai_dict()
        assert d["content"] == ""

    def test_to_openai_dict_special_chars_in_args(self):
        """Test tool call arguments with special/unicode characters."""
        tc = ToolCall(id="call_1", name="search", arguments={"query": 'test "quotes" & <brackets>'})
        msg = Message(role=Role.ASSISTANT, content="", tool_calls=[tc])
        d = msg.to_openai_dict()
        args_str = d["tool_calls"][0]["function"]["arguments"]
        parsed = json.loads(args_str)
        assert parsed["query"] == 'test "quotes" & <brackets>'


class TestRole:
    def test_role_values(self):
        assert Role.SYSTEM.value == "system"
        assert Role.USER.value == "user"
        assert Role.ASSISTANT.value == "assistant"
        assert Role.TOOL.value == "tool"

    def test_role_from_string(self):
        assert Role("user") == Role.USER
        assert Role("assistant") == Role.ASSISTANT

    def test_invalid_role_raises(self):
        with pytest.raises(ValueError):
            Role("invalid_role")


class TestChunk:
    def test_chunk_is_frozen(self):
        chunk = Chunk(id=1, text="test", source="test.pdf")
        with pytest.raises(AttributeError):
            chunk.text = "modified"

    def test_chunk_defaults(self):
        chunk = Chunk(id=1, text="test", source="test.pdf")
        assert chunk.char_offset == 0
        assert chunk.page_number is None
        assert chunk.chapter == ""
        assert chunk.chunk_type == "text"


class TestLLMResponse:
    def test_response_defaults(self):
        resp = LLMResponse(content="hello")
        assert resp.tool_calls == []
        assert resp.finish_reason == "stop"
        assert resp.prompt_tokens == 0

    def test_response_with_tools(self):
        tc = ToolCall(id="call_1", name="search", arguments={})
        resp = LLMResponse(content="", tool_calls=[tc], finish_reason="tool_calls")
        assert len(resp.tool_calls) == 1
        assert resp.finish_reason == "tool_calls"
