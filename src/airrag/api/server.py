"""FastAPI REST API + WebSocket streaming for AirRAG-V2.

Uses ApplicationContext for shared state (no module-level _state dict).

Usage:
    uvicorn airrag.api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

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

app = FastAPI(
    title="AirRAG-V2 API",
    version="2.0.0",
    description="Conversational Agent + RAG API with streaming support",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Application Context ──────────────────────────────────────────────────

ctx = ApplicationContext()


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
            data = await ws.receive_json()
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
        log.error(f"WebSocket error: {e}")
        try:
            await ws.send_json({"type": "error", "data": str(e)})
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

    import shutil
    import tempfile

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        doc = ctx.indexer.index_document(
            tmp_path, parser_backend=parser_backend, parser_quality=parser_quality,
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


# ── Health ───────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "ok" if ctx.initialized else "not_initialized",
        "provider": ctx.llm_client.provider if ctx.llm_client else None,
    }
