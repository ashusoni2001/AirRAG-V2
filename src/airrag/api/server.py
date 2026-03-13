"""FastAPI REST API + WebSocket streaming for AirRAG-V2.

Uses ApplicationContext for shared state (no module-level _state dict).

Usage:
    uvicorn airrag.api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from airrag.api.models import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    InitRequest,
    InitResponse,
    MemoryInfo,
    SessionInfo,
    ToolUsage,
)
from airrag.app import ApplicationContext

log = logging.getLogger(__name__)

# ── Application Context (created before lifespan so endpoints can reference it) ──
ctx = ApplicationContext()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: clean shutdown of ApplicationContext on SIGTERM/SIGINT."""
    log.info("AirRAG-V2 starting up")
    yield
    log.info("AirRAG-V2 shutting down — closing stores and releasing resources")
    await ctx.shutdown()


app = FastAPI(
    title="AirRAG-V2 API",
    version="2.0.0",
    description="Conversational Agent + RAG API with streaming support",
    lifespan=lifespan,
)

# CORS: default to localhost origins; override via AIRRAG_CORS_ORIGINS env var
# (comma-separated list, e.g. "http://localhost:7860,http://localhost:3000")
_cors_origins = os.environ.get(
    "AIRRAG_CORS_ORIGINS",
    "http://localhost:7860,http://localhost:8000,http://127.0.0.1:7860,http://127.0.0.1:8000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global Exception Handler ────────────────────────────────────────────
# Catches unhandled exceptions and returns a safe JSON error instead of
# leaking Python tracebacks (file paths, library versions) to clients.

from starlette.responses import JSONResponse


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = request.headers.get("X-Request-ID", "unknown")
    log.error(f"[{request_id}] Unhandled exception on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


class RequestTracingMiddleware(BaseHTTPMiddleware):
    """Adds request ID and timing to every HTTP request."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
        start = time.perf_counter()

        log.info(f"[{request_id}] {request.method} {request.url.path}")

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        log.info(f"[{request_id}] {response.status_code} ({elapsed_ms:.0f}ms)")

        return response


app.add_middleware(RequestTracingMiddleware)

# ── API Key Authentication (optional) ────────────────────────────────────
# Set AIRRAG_API_KEY env var to enable. When set, all requests must include
# the key as a Bearer token or X-API-Key header. Health endpoint is exempt.

_API_KEY = os.environ.get("AIRRAG_API_KEY", "")
_AUTH_EXEMPT_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

if _API_KEY:
    class APIKeyMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if request.url.path in _AUTH_EXEMPT_PATHS:
                return await call_next(request)
            # WebSocket connections are not handled by BaseHTTPMiddleware
            if request.url.path.startswith("/ws/"):
                return await call_next(request)

            # Check Authorization header (Bearer) or X-API-Key header
            auth = request.headers.get("Authorization", "")
            api_key = request.headers.get("X-API-Key", "")

            if auth.startswith("Bearer "):
                provided = auth[7:]
            elif api_key:
                provided = api_key
            else:
                from starlette.responses import JSONResponse
                return JSONResponse(
                    status_code=401,
                    content={"detail": "API key required. Set Authorization: Bearer <key> or X-API-Key header."},
                )

            if provided != _API_KEY:
                from starlette.responses import JSONResponse
                return JSONResponse(status_code=403, content={"detail": "Invalid API key"})

            return await call_next(request)

    app.add_middleware(APIKeyMiddleware)
    log.info("API key authentication enabled")

# ── Constants ────────────────────────────────────────────────────────────

MAX_CONCURRENT_REQUESTS = int(os.environ.get("AIRRAG_MAX_CONCURRENT", "5"))
_request_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

MAX_UPLOAD_SIZE_MB = int(os.environ.get("AIRRAG_MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
    ".html", ".htm", ".md", ".txt",
    ".png", ".jpg", ".jpeg", ".tiff", ".tif",
    ".bmp", ".gif", ".webp",
    ".tex", ".adoc", ".xml", ".json",
    ".vtt",
    # Audio/video (requires docling[asr] + ffmpeg)
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac",
    ".mp4", ".avi", ".mov", ".mkv",
    # Legacy formats (converted via LibreOffice)
    ".doc", ".ppt", ".xls", ".rtf",
    ".odt", ".ods", ".odp",
}

WS_RECEIVE_TIMEOUT = 300  # seconds — close idle WebSocket after 5 minutes

# ── Application Context ──────────────────────────────────────────────────


def _require_init():
    if not ctx.initialized:
        raise HTTPException(status_code=503, detail="System not initialized. POST /init first.")


# ── Initialization ───────────────────────────────────────────────────────


@app.post("/init", response_model=InitResponse)
async def initialize(req: InitRequest):
    """Initialize or reinitialize the system with a given LLM provider."""
    config_path = Path(__file__).parent.parent.parent.parent / "airrag.toml"
    status = await ctx.initialize(req.provider, config_path)

    docs = ctx.knowledge_store.list_documents()
    tools = [t.name for t in ctx.engine.available_tools]

    return InitResponse(
        status="ok",
        provider=req.provider,
        model=ctx.llm_client.model_id,
        capabilities=ctx.llm_client.capabilities.summary(),
        tools=tools,
        documents=len(docs),
        chunks=ctx.knowledge_store.count_chunks(),
    )


# ── Chat ─────────────────────────────────────────────────────────────────


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Send a message and get a response (non-streaming)."""
    _require_init()

    # Limit concurrent LLM requests to prevent GPU OOM
    # Use non-blocking acquire to avoid TOCTOU race
    try:
        await asyncio.wait_for(_request_semaphore.acquire(), timeout=0.0)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429,
            detail=f"Too many concurrent requests (max {MAX_CONCURRENT_REQUESTS}). Try again shortly.",
        )

    try:
        session_id = req.session_id
        user_id = req.user_id or "default_user"

        if not session_id:
            session = ctx.state_store.create_session(user_id)
            session_id = session.session_id

        from airrag.conversation.engine import EventType

        full_response = ""
        tools_used = []

        async for event in ctx.engine.run_turn(
            session_id=session_id,
            user_id=user_id,
            user_message=req.message,
        ):
            if event.type == EventType.RESPONSE:
                full_response = event.data
            elif event.type == EventType.TOOL_CALL:
                for tc in event.data:
                    tools_used.append(ToolUsage(
                        name=tc["name"],
                        query=tc["arguments"].get("query", ""),
                    ))

        return ChatResponse(
            response=full_response,
            session_id=session_id,
            tools_used=tools_used,
        )
    finally:
        _request_semaphore.release()


# ── WebSocket Streaming ─────────────────────────────────────────────────


@app.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket):
    """WebSocket endpoint for streaming chat responses."""
    await ws.accept()

    if not ctx.initialized:
        await ws.send_json({"type": "error", "data": "System not initialized"})
        await ws.close()
        return

    try:
        while True:
            # Timeout idle connections to prevent resource leaks
            try:
                data = await asyncio.wait_for(
                    ws.receive_json(), timeout=WS_RECEIVE_TIMEOUT,
                )
            except asyncio.TimeoutError:
                log.info("WebSocket idle timeout — closing connection")
                await ws.close(code=1000, reason="Idle timeout")
                return

            message = data.get("message", "")
            session_id = data.get("session_id")
            user_id = data.get("user_id", "default_user")

            if not message:
                await ws.send_json({"type": "error", "data": "Empty message"})
                continue

            if not session_id:
                session = ctx.state_store.create_session(user_id)
                session_id = session.session_id
                await ws.send_json({"type": "session", "data": session_id})

            from airrag.conversation.engine import EventType

            async for event in ctx.engine.run_turn(
                session_id=session_id,
                user_id=user_id,
                user_message=message,
            ):
                await ws.send_json({
                    "type": event.type.value,
                    "data": event.data,
                })

            await ws.send_json({"type": "done"})

    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")
    except Exception as e:
        log.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await ws.send_json({"type": "error", "data": str(e)})
        except Exception:
            pass
        try:
            await ws.close(code=1011, reason="Internal error")
        except Exception:
            pass


# ── Documents ────────────────────────────────────────────────────────────


@app.post("/documents/upload", response_model=DocumentInfo)
async def upload_document(
    file: UploadFile,
    parser_backend: str = "auto",
    parser_quality: str = "standard",
    collection: str | None = None,
):
    """Upload and index a document."""
    _require_init()

    import tempfile

    # Validate file extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{suffix}'. "
                   f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # Validate parser_backend and parser_quality values
    if parser_backend not in ("auto", "docling", "pdfplumber", "marker"):
        raise HTTPException(status_code=400, detail=f"Invalid parser_backend: '{parser_backend}'")
    if parser_quality not in ("fast", "standard", "full"):
        raise HTTPException(status_code=400, detail=f"Invalid parser_quality: '{parser_quality}'")

    # Write to temp file with size limit check
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            bytes_written = 0
            while True:
                chunk = await file.read(8192)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Maximum size: {MAX_UPLOAD_SIZE_MB} MB",
                    )
                tmp.write(chunk)

        doc = ctx.indexer.index_document(
            tmp_path, parser_backend=parser_backend, parser_quality=parser_quality,
            collection=collection or "default",
        )
        return DocumentInfo(
            id=doc.id,
            filename=file.filename,
            file_type=doc.file_type,
            num_pages=doc.num_pages,
            num_chunks=doc.num_chunks,
            size_bytes=doc.size_bytes,
            parser=parser_backend,
        )
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)


@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """List all indexed documents."""
    _require_init()
    docs = ctx.knowledge_store.list_documents()
    return [
        DocumentInfo(
            id=d.id,
            filename=d.filename,
            file_type=d.file_type,
            num_pages=d.num_pages,
            num_chunks=d.num_chunks,
            size_bytes=d.size_bytes,
        )
        for d in docs
    ]


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: int):
    """Delete a document and its chunks."""
    _require_init()
    ctx.knowledge_store.delete_document(doc_id)
    return {"status": "deleted", "doc_id": doc_id}


# ── Sessions ─────────────────────────────────────────────────────────────


@app.get("/sessions", response_model=list[SessionInfo])
async def list_sessions(user_id: str = "default_user", limit: int = 20):
    """List recent sessions."""
    _require_init()
    sessions = ctx.state_store.list_sessions(user_id, limit=limit)
    return [
        SessionInfo(
            session_id=s.session_id,
            title=s.title or "Untitled",
            created_at=s.created_at,
        )
        for s in sessions
    ]


@app.post("/sessions", response_model=SessionInfo)
async def create_session(user_id: str = "default_user"):
    """Create a new session."""
    _require_init()
    session = ctx.state_store.create_session(user_id)
    return SessionInfo(
        session_id=session.session_id,
        title="",
        created_at=session.created_at,
    )


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session."""
    _require_init()
    ctx.state_store.delete_session(session_id)
    return {"status": "deleted"}


@app.post("/sessions/cleanup")
async def cleanup_sessions(max_age_days: int = 30):
    """Delete sessions older than max_age_days."""
    _require_init()
    deleted = ctx.state_store.cleanup_old_sessions(max_age_days)
    return {"status": "ok", "deleted": deleted, "max_age_days": max_age_days}


# ── Memory ───────────────────────────────────────────────────────────────


@app.get("/memories", response_model=list[MemoryInfo])
async def list_memories(user_id: str = "default_user", limit: int = 20):
    """List active memories for a user."""
    _require_init()
    memories = ctx.state_store.get_memories(user_id, active_only=True, limit=limit)
    return [
        MemoryInfo(
            memory_id=m.memory_id,
            fact=m.fact,
            category=m.category,
            confidence=m.confidence,
            created_at=m.created_at,
        )
        for m in memories
    ]


@app.delete("/memories/{memory_id}")
async def delete_memory(memory_id: int):
    """Deactivate a memory (soft delete)."""
    _require_init()
    ctx.state_store.deactivate_memory(memory_id)
    return {"status": "deactivated", "memory_id": memory_id}


# ── Health ───────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    """Health check with component status."""
    components = {}

    if ctx.knowledge_store:
        try:
            doc_count = len(ctx.knowledge_store.list_documents())
            chunk_count = ctx.knowledge_store.count_chunks()
            components["knowledge_store"] = {
                "status": "ok", "documents": doc_count, "chunks": chunk_count,
            }
        except Exception as e:
            components["knowledge_store"] = {"status": "error", "error": str(e)}

    if ctx.embedder:
        components["embedder"] = {
            "status": "ok",
            "device": getattr(ctx.embedder, "device", "unknown"),
            "dimension": getattr(ctx.embedder, "dimension", 0),
        }

    if ctx.llm_client:
        components["llm"] = {
            "status": "ok",
            "provider": ctx.llm_client.provider,
            "model": ctx.llm_client.model_id,
        }

    # GPU status
    try:
        import torch
        if torch.cuda.is_available():
            mem = torch.cuda.mem_get_info(0)
            components["gpu"] = {
                "status": "ok",
                "device": torch.cuda.get_device_name(0),
                "vram_free_mb": round(mem[0] / 1024 / 1024),
                "vram_total_mb": round(mem[1] / 1024 / 1024),
            }
    except Exception:
        pass

    return {
        "status": "ok" if ctx.initialized else "not_initialized",
        "provider": ctx.llm_client.provider if ctx.llm_client else None,
        "components": components,
    }
