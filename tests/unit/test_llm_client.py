"""Tests for LLMClient: initialization, provider switching, error handling.

NOTE: These tests use mocking — no actual API calls are made.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from airrag.config import AirRAGConfig
from airrag.llm.client import LLMClient, ProviderCapabilities
from airrag.types import LLMResponse, Message, Role


class TestLLMClientInit:
    def test_provider_from_config(self):
        config = AirRAGConfig.default()
        config.llm.provider = "ollama"
        client = LLMClient(config)
        assert client.provider == "ollama"

    def test_capabilities_raises_before_init(self):
        config = AirRAGConfig.default()
        client = LLMClient(config)
        with pytest.raises(RuntimeError, match="not initialized"):
            _ = client.capabilities

    def test_chat_raises_before_init(self):
        config = AirRAGConfig.default()
        client = LLMClient(config)
        with pytest.raises(RuntimeError, match="not initialized"):
            import asyncio
            asyncio.run(client.chat([Message(role=Role.USER, content="test")]))

    def test_model_id_openai(self):
        config = AirRAGConfig.default()
        config.llm.provider = "openai"
        config.llm.openai.model = "gpt-4o"
        client = LLMClient(config)
        assert client.model_id == "gpt-4o"

    def test_model_id_anthropic(self):
        config = AirRAGConfig.default()
        config.llm.provider = "anthropic"
        client = LLMClient(config)
        assert client.model_id == "claude-sonnet-4-6"

    def test_model_id_ollama(self):
        config = AirRAGConfig.default()
        config.llm.provider = "ollama"
        client = LLMClient(config)
        assert client.model_id == "llama3.2:1b"

    def test_model_id_unknown_provider(self):
        config = AirRAGConfig.default()
        config.llm.provider = "fake"
        client = LLMClient(config)
        assert client.model_id == "unknown"

    @pytest.mark.asyncio
    async def test_init_unknown_provider_raises(self):
        config = AirRAGConfig.default()
        config.llm.provider = "fake_provider"
        client = LLMClient(config)
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            await client.initialize()


class TestLLMClientShutdown:
    @pytest.mark.asyncio
    async def test_shutdown_resets_state(self):
        config = AirRAGConfig.default()
        client = LLMClient(config)
        client._initialized = True
        client._client = MagicMock()
        client._client.close = AsyncMock()
        await client.shutdown()
        assert client._initialized is False
        assert client._client is None

    @pytest.mark.asyncio
    async def test_shutdown_without_init(self):
        config = AirRAGConfig.default()
        client = LLMClient(config)
        # Should not crash
        await client.shutdown()


class TestProviderCapabilities:
    def test_summary(self):
        caps = ProviderCapabilities(
            tool_use=True, vision=True, streaming=True,
            max_context=128000, json_mode=True,
        )
        summary = caps.summary()
        assert "tools" in summary
        assert "vision" in summary
        assert "streaming" in summary

    def test_summary_no_capabilities(self):
        caps = ProviderCapabilities(
            tool_use=False, vision=False, streaming=False,
            max_context=4096, json_mode=False,
        )
        summary = caps.summary()
        assert "tools" not in summary
        assert "vision" not in summary


class TestCleanLocalResponse:
    def test_removes_think_tags(self):
        text = "Some text <think>internal reasoning here</think> final answer"
        result = LLMClient._clean_local_response(text)
        assert "<think>" not in result
        assert "internal reasoning" not in result
        assert "final answer" in result

    def test_no_think_tags(self):
        text = "Normal response without think tags"
        result = LLMClient._clean_local_response(text)
        assert result == text

    def test_empty_string(self):
        result = LLMClient._clean_local_response("")
        assert result == ""

    def test_multiline_think_block(self):
        text = "Start <think>\nLine 1\nLine 2\n</think> End"
        result = LLMClient._clean_local_response(text)
        assert "Line 1" not in result
        assert "End" in result
