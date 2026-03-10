"""Shared fixtures for all tests."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from airrag.config import AirRAGConfig
from airrag.types import (
    Chunk,
    Document,
    LLMResponse,
    Memory,
    Message,
    Role,
    Session,
    ToolCall,
    Turn,
)


@pytest.fixture
def config():
    """Default AirRAG config for testing."""
    return AirRAGConfig.default()


@pytest.fixture
def tmp_db(tmp_path):
    """Temporary database path."""
    return str(tmp_path / "test.db")


@pytest.fixture
def sample_chunks():
    """Sample chunk objects."""
    return [
        Chunk(id=1, text="The quick brown fox jumps over the lazy dog.", source="test.pdf", page_number=1),
        Chunk(id=2, text="Machine learning is a subset of artificial intelligence.", source="test.pdf", page_number=2),
        Chunk(id=3, text="Neural networks are inspired by biological neurons.", source="test.pdf", page_number=3),
    ]


@pytest.fixture
def sample_embedding():
    """Sample 1024-dim embedding vector (bge-m3)."""
    rng = np.random.default_rng(42)
    vec = rng.standard_normal(1024).astype(np.float32)
    return vec / np.linalg.norm(vec)


@pytest.fixture
def sample_embeddings():
    """Batch of 3 sample embeddings (1024-dim, bge-m3)."""
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((3, 1024)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


@pytest.fixture
def mock_llm_response():
    """Mock LLM response with no tool calls."""
    return LLMResponse(
        content="This is a test response.",
        tool_calls=[],
        finish_reason="stop",
        prompt_tokens=50,
        completion_tokens=20,
    )


@pytest.fixture
def mock_llm_response_with_tools():
    """Mock LLM response requesting a tool call."""
    return LLMResponse(
        content="",
        tool_calls=[
            ToolCall(id="call_123", name="rag_search", arguments={"query": "test query"}),
        ],
        finish_reason="tool_calls",
        prompt_tokens=50,
        completion_tokens=20,
    )


@pytest.fixture
def sample_messages():
    """Sample conversation messages."""
    return [
        Message(role=Role.SYSTEM, content="You are a helpful assistant."),
        Message(role=Role.USER, content="What is machine learning?"),
    ]


@pytest.fixture
def sample_turns():
    """Sample conversation turns."""
    return [
        Turn(turn_id=1, session_id="sess_abc", role="user", content="Hello", created_at="2024-01-01T00:00:00"),
        Turn(turn_id=2, session_id="sess_abc", role="assistant", content="Hi! How can I help?", created_at="2024-01-01T00:00:01"),
    ]


@pytest.fixture
def sample_memories():
    """Sample memory objects."""
    return [
        Memory(memory_id=1, user_id="test_user", fact="User prefers Python", category="preference"),
        Memory(memory_id=2, user_id="test_user", fact="User's name is Ashu", category="entity"),
    ]
