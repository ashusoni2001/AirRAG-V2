"""Pydantic models for the AirRAG-V2 REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ── Request Models ────────────────────────────────────────────────────────


class InitRequest(BaseModel):
    provider: Literal["openai", "anthropic", "ollama", "local"] = Field(
        default="openai",
        description="LLM provider: openai, anthropic, ollama, or local",
    )


class ChatRequest(BaseModel):
    message: str = Field(
        ..., description="User message", min_length=1, max_length=50_000,
    )
    session_id: str | None = Field(
        default=None, description="Session ID (auto-created if None)", max_length=100,
    )
    user_id: str | None = Field(
        default="default_user", description="User ID", max_length=100,
    )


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


# ── Admin Models ─────────────────────────────────────────────────────────


class UserInfo(BaseModel):
    user_id: str
    role: str
    display_name: str = ""
    channel: str = ""
    channel_user_id: str = ""
    is_active: bool = True
    created_at: str = ""


class UpdateRoleRequest(BaseModel):
    role: Literal["admin", "employee"] = Field(
        ..., description="New role for the user",
    )


class GrantPermissionRequest(BaseModel):
    user_id: str = Field(..., description="User to grant permission to", max_length=100)
    doc_id: int = Field(..., description="Document ID to grant access to")


class RevokePermissionRequest(BaseModel):
    user_id: str = Field(..., description="User to revoke permission from", max_length=100)
    doc_id: int = Field(..., description="Document ID to revoke access for")
