"""Core data types for AirRAG-V2."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── LLM Types ──────────────────────────────────────────────────────────────


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class Message:
    role: Role
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def to_openai_dict(self) -> dict:
        """Convert to OpenAI chat completion message format."""
        msg: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": _serialize_args(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        return msg


@dataclass(slots=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"  # "stop" | "tool_calls" | "length"
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ── Document & Chunk Types ─────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Chunk:
    id: int
    text: str
    source: str
    char_offset: int = 0
    page_number: int | None = None
    chapter: str = ""
    chunk_type: str = "text"  # "text" | "table" | "image"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int


@dataclass(frozen=True, slots=True)
class Document:
    id: int
    filename: str
    file_type: str
    num_pages: int
    num_chunks: int
    size_bytes: int


# ── Session & Memory Types ─────────────────────────────────────────────────


@dataclass(slots=True)
class Turn:
    turn_id: int
    session_id: str
    role: str
    content: str
    tool_calls_json: str | None = None
    tool_results_json: str | None = None
    token_count: int = 0
    created_at: str = ""


@dataclass(slots=True)
class Session:
    session_id: str
    user_id: str
    title: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class Memory:
    memory_id: int
    user_id: str
    fact: str
    category: str  # "preference" | "entity" | "decision" | "context"
    confidence: float = 1.0
    source_session_id: str = ""
    is_active: bool = True
    created_at: str = ""
    access_count: int = 0


# ── Query Result ───────────────────────────────────────────────────────────


@dataclass(slots=True)
class QueryResult:
    answer: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    from_cache: bool = False
    token_usage: dict[str, int] = field(default_factory=dict)


# ── Helpers ────────────────────────────────────────────────────────────────


def _serialize_args(args: dict) -> str:
    import json

    return json.dumps(args)
