"""Pydantic models for the AirRAG-V2 REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Request Models ────────────────────────────────────────────────────────


class InitRequest(BaseModel):
    provider: str = Field(
        default="openai",
        description="LLM provider: openai, anthropic, ollama, or local",
    )


class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    session_id: str | None = Field(default=None, description="Session ID (auto-created if None)")
    user_id: str | None = Field(default="default_user", description="User ID")


# ── Response Models ───────────────────────────────────────────────────────


class InitResponse(BaseModel):
    status: str
    provider: str
    model: str
    capabilities: str
    tools: list[str]
    documents: int
    chunks: int


class ToolUsage(BaseModel):
    name: str
    query: str = ""


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tools_used: list[ToolUsage] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    id: int
    filename: str
    file_type: str
    num_pages: int
    num_chunks: int
    size_bytes: int
    parser: str = ""


class SessionInfo(BaseModel):
    session_id: str
    title: str
    created_at: str = ""


class MemoryInfo(BaseModel):
    memory_id: int
    fact: str
    category: str
    confidence: float
    created_at: str = ""
