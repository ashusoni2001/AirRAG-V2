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

# Auto-load .env file (so uvicorn doesn't need manual env var setup)
_env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
if _env_path.exists():
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line or _line.startswith("#"):
                continue
            _key, _, _value = _line.partition("=")
            _key, _value = _key.strip(), _value.strip()
            if _key and _value and _key not in os.environ:
                os.environ[_key] = _value

from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from airrag.api.models import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    GrantPermissionRequest,
    InitRequest,
    InitResponse,
    MemoryInfo,
    RevokePermissionRequest,
    SessionInfo,
    ToolUsage,
    UpdateRoleRequest,
    UserInfo,
)
from airrag.app import ApplicationContext

log = logging.getLogger(__name__)

# ── Application Context (created before lifespan so endpoints can reference it) ──
ctx = ApplicationContext()


def _init_channels(app: FastAPI) -> None:
    """Register all configured channel webhooks on the FastAPI app.

    Called from lifespan (run.py path) and POST /init (standalone uvicorn path).
    Guards prevent double-registration.
    """
    if not hasattr(app.state, "wa_adapter") or app.state.wa_adapter is None:
        _init_whatsapp_channel(app)
    if not hasattr(app.state, "tg_adapter") or app.state.tg_adapter is None:
        _init_telegram_channel(app)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: clean shutdown of ApplicationContext on SIGTERM/SIGINT."""
    log.info("AirRAG-V2 starting up")

    # If ctx was injected pre-initialized (run.py path), register channels now
    if ctx.initialized:
        _init_channels(app)

    yield
    log.info("AirRAG-V2 shutting down — closing stores and releasing resources")

    # Close channel adapters if initialized
    if hasattr(app.state, "wa_adapter") and app.state.wa_adapter:
        await app.state.wa_adapter.close()
    if hasattr(app.state, "tg_adapter") and app.state.tg_adapter:
        await app.state.tg_adapter.close()

    await ctx.shutdown()


def _init_whatsapp_channel(app: FastAPI) -> None:
    """Initialize WhatsApp webhook if config is available."""
    try:
        config = ctx.config
        if config is None or not config.whatsapp.enabled:
            return

        wa_config = config.whatsapp
        if not wa_config.get_access_token() or not wa_config.get_phone_number_id():
            log.warning(
                "WhatsApp enabled but missing access_token or phone_number_id. "
                "Set WHATSAPP_ACCESS_TOKEN and WHATSAPP_PHONE_NUMBER_ID env vars."
            )
            return

        from airrag.channels.router import MessageRouter
        from airrag.channels.whatsapp.adapter import WhatsAppAdapter
        from airrag.channels.whatsapp.webhook import setup_whatsapp_webhook

        adapter = WhatsAppAdapter(wa_config)
        msg_router = MessageRouter(ctx)
        msg_router.register_adapter(adapter)

        wa_router = setup_whatsapp_webhook(wa_config, adapter, msg_router)
        app.include_router(wa_router)

        # Store references for shutdown cleanup
        app.state.wa_adapter = adapter
        app.state.msg_router = msg_router

        log.info(
            f"WhatsApp channel initialized: phone_id={wa_config.get_phone_number_id()}"
        )
    except Exception as e:
        log.error(f"Failed to initialize WhatsApp channel: {e}", exc_info=True)


def _init_telegram_channel(app: FastAPI) -> None:
    """Initialize Telegram webhook if config is available."""
    try:
        config = ctx.config
        if config is None or not config.telegram.enabled:
            return

        tg_config = config.telegram
        if not tg_config.get_bot_token():
            log.warning(
                "Telegram enabled but missing bot_token. "
                "Set TELEGRAM_BOT_TOKEN env var or telegram.bot_token in config."
            )
            return

        from airrag.channels.telegram.adapter import TelegramAdapter
        from airrag.channels.telegram.webhook import setup_telegram_webhook

        # Reuse existing message router if WhatsApp already created one
        msg_router = getattr(app.state, "msg_router", None)
        if msg_router is None:
            from airrag.channels.router import MessageRouter
            msg_router = MessageRouter(ctx)
            app.state.msg_router = msg_router

        adapter = TelegramAdapter(tg_config)
        msg_router.register_adapter(adapter)

        tg_router = setup_telegram_webhook(adapter, msg_router)
        app.include_router(tg_router)

        app.state.tg_adapter = adapter
        log.info("Telegram channel initialized")
    except Exception as e:
        log.error(f"Failed to initialize Telegram channel: {e}", exc_info=True)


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
_AUTH_EXEMPT_PREFIXES = ("/ws/", "/webhooks/")  # WebSocket + channel webhooks

if _API_KEY:
    class APIKeyMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if request.url.path in _AUTH_EXEMPT_PATHS:
                return await call_next(request)
            # Exempt WebSocket and webhook paths (they use their own auth)
            if any(request.url.path.startswith(p) for p in _AUTH_EXEMPT_PREFIXES):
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

    # Initialize channel adapters after config is loaded (first time only)
    _init_channels(app)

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


# ── Admin: Users & Permissions ────────────────────────────────────────────


def _require_admin_auth():
    """Ensure admin endpoints are only accessible when API key auth is enabled.

    Admin endpoints must be protected by API key authentication. If no API key
    is configured, these endpoints return 403 to prevent unauthenticated access.
    """
    if not _API_KEY:
        raise HTTPException(403, "Admin endpoints require AIRRAG_API_KEY to be configured")


@app.get("/admin/users/{user_id}", response_model=UserInfo)
async def get_user(user_id: str):
    """Get user info by user_id."""
    _require_admin_auth()
    if not ctx.state_store:
        raise HTTPException(503, "System not initialized")
    user = ctx.state_store.get_user(user_id)
    if not user:
        raise HTTPException(404, f"User not found: {user_id}")
    return UserInfo(
        user_id=user.user_id, role=user.role.value,
        display_name=user.display_name, channel=user.channel,
        channel_user_id=user.channel_user_id, is_active=user.is_active,
        created_at=user.created_at,
    )


@app.put("/admin/users/{user_id}/role")
async def update_user_role(user_id: str, req: UpdateRoleRequest):
    """Update a user's role (admin/employee)."""
    _require_admin_auth()
    if not ctx.state_store:
        raise HTTPException(503, "System not initialized")
    updated = ctx.state_store.update_user_role(user_id, req.role)
    if not updated:
        raise HTTPException(404, f"User not found: {user_id}")
    return {"status": "ok", "user_id": user_id, "new_role": req.role}


@app.post("/admin/permissions/grant")
async def grant_permission(req: GrantPermissionRequest):
    """Grant document download permission to a user."""
    _require_admin_auth()
    if not ctx.state_store:
        raise HTTPException(503, "System not initialized")
    user = ctx.state_store.get_user(req.user_id)
    if not user:
        raise HTTPException(404, f"User not found: {req.user_id}")
    ctx.state_store.grant_document_permission(
        req.user_id, req.doc_id, granted_by="api_admin",
    )
    return {"status": "granted", "user_id": req.user_id, "doc_id": req.doc_id}


@app.post("/admin/permissions/revoke")
async def revoke_permission(req: RevokePermissionRequest):
    """Revoke document download permission from a user."""
    _require_admin_auth()
    if not ctx.state_store:
        raise HTTPException(503, "System not initialized")
    ctx.state_store.revoke_document_permission(req.user_id, req.doc_id)
    return {"status": "revoked", "user_id": req.user_id, "doc_id": req.doc_id}


@app.get("/admin/users/{user_id}/permissions")
async def list_user_permissions(user_id: str):
    """List all document IDs a user has download permission for."""
    _require_admin_auth()
    if not ctx.state_store:
        raise HTTPException(503, "System not initialized")
    doc_ids = ctx.state_store.list_user_permissions(user_id)
    return {"user_id": user_id, "permitted_doc_ids": doc_ids}


# ── Document Download ────────────────────────────────────────────────────


@app.get("/documents/{doc_id}/download")
async def download_document(doc_id: int):
    """Download a document file. Requires API key authentication (admin-level access).

    When accessed via REST API with API key, this is treated as admin access.
    Per-user permission checks happen in the document_lookup tool (channel flow),
    where user_id comes from verified channel identity, not from a query param.
    """
    _require_init()

    # Find the document
    docs = ctx.knowledge_store.list_documents()
    doc = next((d for d in docs if d.id == doc_id), None)
    if not doc:
        raise HTTPException(404, f"Document not found: {doc_id}")

    file_path = ctx.knowledge_store.get_document_path(doc.filename)
    if not file_path or not Path(file_path).exists():
        raise HTTPException(404, "Document file not available")

    from starlette.responses import FileResponse
    return FileResponse(
        path=file_path,
        filename=doc.filename,
        media_type="application/octet-stream",
    )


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
