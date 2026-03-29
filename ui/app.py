"""AirRAG-V2 Gradio Chat UI.

Uses ApplicationContext for shared state (no module-level globals).
Persistent asyncio event loop thread (no asyncio.run() per message).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import queue as _queue_module
import threading
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Load .env file if it exists
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

import gradio as gr

from airrag.app import ApplicationContext
from airrag.conversation.engine import EventType

log = logging.getLogger(__name__)

# ── Persistent Event Loop ────────────────────────────────────────────────

_loop: asyncio.AbstractEventLoop | None = None
_loop_thread: threading.Thread | None = None
_loop_lock = threading.Lock()


def _get_event_loop() -> asyncio.AbstractEventLoop:
    """Get or create a persistent event loop running in a background thread."""
    global _loop, _loop_thread
    if _loop is not None and _loop.is_running():
        return _loop

    with _loop_lock:
        # Double-check after acquiring lock
        if _loop is not None and _loop.is_running():
            return _loop

        _loop = asyncio.new_event_loop()

        def _run_loop():
            asyncio.set_event_loop(_loop)
            _loop.run_forever()

        _loop_thread = threading.Thread(target=_run_loop, daemon=True, name="airrag-event-loop")
        _loop_thread.start()
        log.info("Persistent event loop started on background thread")
        return _loop


def _run_async(coro, timeout: float = 300):
    """Run a coroutine on the persistent event loop and wait for the result."""
    loop = _get_event_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result(timeout=timeout)


# ── Application State ────────────────────────────────────────────────────

ctx = ApplicationContext()
current_session_id: str | None = None
current_user_id: str = "admin"


# ── Ollama Model Detection ──────────────────────────────────────────────


def detect_ollama_models(base_url: str = "http://localhost:11434") -> list[str]:
    """Query Ollama API to discover locally available models.

    Returns a list of model names (e.g., ["llama3.2:1b", "qwen2.5:7b"]).
    Returns an empty list if Ollama is unreachable.
    """
    import urllib.request
    import urllib.error

    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/tags",
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            models = [m["name"] for m in data.get("models", [])]
            log.info(f"Ollama models detected: {models}")
            return sorted(models)
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        log.warning(f"Could not detect Ollama models: {e}")
        return []


# ── Initialization ───────────────────────────────────────────────────────


def sync_initialize(
    provider: str,
    pipeline_mode: str = "Base (Dense + BM25)",
    ollama_model: str = "",
) -> str:
    """Initialize the system with the given provider and pipeline mode."""
    try:
        config_path = Path(__file__).parent.parent / "airrag.toml"

        # Set bgem3 enabled based on UI selection BEFORE initialize
        # Load config first so we can set the flag
        from airrag.config import AirRAGConfig
        if config_path.exists():
            ctx.config = AirRAGConfig.from_toml(config_path)
        else:
            ctx.config = AirRAGConfig.default()
        ctx.config.bgem3.enabled = (pipeline_mode == "Full (Dense + Sparse + ColBERT)")

        # Set Ollama model if provider is ollama and a model was selected
        if provider == "ollama" and ollama_model and ollama_model.strip():
            ctx.config.llm.ollama.model = ollama_model.strip()
            log.info(f"Ollama model selected: {ctx.config.llm.ollama.model}")

        log.info(f"Initializing: provider={provider}, pipeline={pipeline_mode}")
        status = _run_async(ctx.initialize(provider, config_path))
        return status
    except Exception as e:
        error_msg = str(e)
        log.error(f"Initialize failed: {e}", exc_info=True)
        if "401" in error_msg or "authentication" in error_msg.lower():
            return f"FAILED: Invalid API key for {provider}. Check your .env file."
        elif "connection" in error_msg.lower() or "connect" in error_msg.lower():
            return f"FAILED: Cannot connect to {provider}. Is it running?"
        else:
            return f"FAILED: {type(e).__name__}: {error_msg}"


# ── Document Upload ──────────────────────────────────────────────────────


def upload_document(
    file, parser_backend: str = "Auto-Select", parser_quality: str = "Standard",
) -> str:
    """Handle document upload and indexing."""
    if not ctx.indexer:
        return "System not initialized. Click Initialize first."

    if file is None:
        return "No file selected."

    # Map UI label to backend value
    backend_map = {
        "Auto-Select": "auto",
        "Docling (OCR + Tables + Structure)": "docling",
        "Marker (Fast GPU + OCR + Tables)": "marker",
        "pdfplumber (Text-only, Faster)": "pdfplumber",
    }
    backend = backend_map.get(parser_backend, "auto")

    quality_map = {
        "Fast (text + tables only)": "fast",
        "Standard (+ OCR)": "standard",
        "Full (+ image/chart descriptions)": "full",
    }
    quality = quality_map.get(parser_quality, "standard")

    try:
        file_path = Path(file.name if hasattr(file, 'name') else file)

        if not file_path.exists():
            return f"Error: File not found at {file_path}"

        if file_path.stat().st_size == 0:
            return "Error: File is empty (0 bytes)."

        # Index with base pipeline (always — for documents table + base chunks)
        doc = ctx.indexer.index_document(
            file_path, parser_backend=backend, parser_quality=quality,
        )

        pipeline_label = "Base"

        # If BGEM3 is enabled, also index with the full pipeline
        # (reads chunks from base store — no re-parsing)
        if ctx.config and ctx.config.bgem3.enabled and ctx._bgem3_store and ctx._bgem3_embedder:
            try:
                _index_bgem3(doc.id, doc.filename)
                pipeline_label = "Base + BGEM3"
            except Exception as e:
                log.error(f"BGEM3 indexing failed (base succeeded): {e}", exc_info=True)
                pipeline_label = "Base only (BGEM3 failed)"

        if doc.num_chunks == 0:
            return (
                f"Warning: {doc.filename} was indexed but produced 0 chunks.\n"
                f"The file may be empty, encrypted, or in an unsupported format."
            )

        return (
            f"Indexed: {doc.filename}\n"
            f"  Pipeline: {pipeline_label} | Parser: {parser_backend} | "
            f"Quality: {parser_quality} | Type: {doc.file_type} | "
            f"Pages: {doc.num_pages} | Chunks: {doc.num_chunks} | "
            f"Size: {doc.size_bytes:,} bytes"
        )
    except ValueError as e:
        return f"Unsupported file: {str(e)}"
    except Exception as e:
        log.error(f"Upload failed: {e}", exc_info=True)
        return f"Error: {type(e).__name__}: {str(e)}"


def _index_bgem3(doc_id: int, doc_filename: str) -> None:
    """Index a document into the BGEM3 store using chunks from the base store.

    Reads already-parsed chunks from the base KnowledgeStore (no re-parsing),
    then embeds with BGEM3Embedder and stores in the BGEM3Store.
    Cleans up on failure to avoid zombie state.
    """
    embedder = ctx._bgem3_embedder
    store = ctx._bgem3_store
    base_store = ctx.knowledge_store

    # Check if already indexed in BGEM3 store
    existing_count = store.count_chunks_for_doc(doc_id)
    if existing_count > 0:
        log.info(f"Document {doc_id} already has {existing_count} chunks in BGEM3 store")
        return

    # Read chunks from base store (already parsed, no re-parsing)
    base_table = base_store._chunks_table
    if base_table is None:
        log.warning(f"BGEM3: Base store has no chunks table, skipping {doc_filename}")
        return

    from airrag.types import Chunk
    try:
        rows = (
            base_table.search()
            .where(f"doc_id = {int(doc_id)}")
            .select(["chunk_id", "text", "source", "char_offset", "page_number", "chapter", "chunk_type", "collection"])
            .limit(None)
            .to_list()
        )
    except Exception as e:
        log.error(f"BGEM3: Failed to read base chunks for doc {doc_id}: {e}")
        return

    if not rows:
        log.warning(f"BGEM3: No chunks in base store for doc {doc_id}")
        return

    # Use the collection from the first chunk (all chunks in a doc share the same collection)
    collection = rows[0].get("collection", "default")

    chunks = [
        Chunk(
            id=0, text=r["text"], source=r["source"],
            char_offset=r["char_offset"], page_number=r["page_number"],
            chapter=r["chapter"], chunk_type=r["chunk_type"],
        )
        for r in rows
    ]

    # Insert chunk IDs into BGEM3 store
    chunk_ids = store.insert_chunks(doc_id, chunks, collection=collection)

    # Embed with BGEM3 (dense + sparse + ColBERT in one pass)
    # Cleanup on failure to avoid zombie pending chunks
    try:
        batch_size = 64
        texts = [c.text for c in chunks]
        for batch_start in range(0, len(texts), batch_size):
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            batch_ids = chunk_ids[batch_start:batch_end]

            output = embedder.encode_documents(batch_texts)

            store.insert_embeddings(
                chunk_ids=batch_ids,
                dense_embeddings=output.dense,
                sparse_weights_list=output.sparse,
                colbert_vecs_list=output.colbert,
            )
    except Exception as e:
        log.error(
            f"BGEM3 embedding failed for {doc_filename}: {e}. "
            f"Cleaning up partial data."
        )
        store.delete_doc_chunks(doc_id)
        raise

    # Build FTS index for fallback
    store.create_fts_index()

    m3_count = store.count_chunks()
    log.info(
        f"BGEM3 indexed {doc_filename}: {len(chunks)} chunks "
        f"(total in m3 store: {m3_count})"
    )


def get_doc_list() -> str:
    if not ctx.knowledge_store or not ctx.initialized:
        return "No documents indexed. Initialize the system first."
    try:
        docs = ctx.knowledge_store.list_documents()
    except (AssertionError, Exception):
        return "No documents indexed. Initialize the system first."
    if not docs:
        return "No documents indexed."
    lines = []
    for d in docs:
        lines.append(f"- **{d.filename}** ({d.file_type}) — {d.num_chunks} chunks, {d.num_pages} pages")
    return "\n".join(lines)


# ── Memory Indicator ─────────────────────────────────────────────────────


def get_memory_info() -> str:
    if not ctx.state_store or not ctx.initialized:
        return "Memory: not initialized"
    try:
        count = ctx.state_store.count_memories(current_user_id)
    except (RuntimeError, Exception):
        return "Memory: not initialized"
    if count == 0:
        return "No memories stored yet."
    memories = ctx.state_store.get_memories(current_user_id, active_only=True, limit=10)
    lines = [f"**{count} active memories:**"]
    for m in memories:
        lines.append(f"- [{m.category}] {m.fact}")
    if count > 10:
        lines.append(f"_...and {count - 10} more_")
    return "\n".join(lines)


# ── Speed optimization state ─────────────────────────────────────────────

_direct_rag_enabled = False
_no_expansion_enabled = False


# ── Response Post-Processing ──────────────────────────────────────────────

import re as _re_download
_DOWNLOAD_PATTERN = _re_download.compile(r"\[DOWNLOAD:(.+?)\]")


def _postprocess_for_gradio(text: str) -> str:
    """Convert channel-agnostic [DOWNLOAD:path] markers to Gradio file links.

    Only serves files within the configured documents directory to prevent
    path traversal attacks from LLM-hallucinated paths.
    """
    from airrag.channels.base import validate_download_path

    # Resolve allowed documents directory (use config if available, else default)
    documents_dir = "data/documents"
    if ctx.config and hasattr(ctx.config, "storage"):
        documents_dir = ctx.config.storage.documents_dir
    extra_dirs = ctx.knowledge_store.get_document_dirs() if ctx.knowledge_store else []

    def _replace_download(match):
        file_path = match.group(1)
        if not validate_download_path(file_path, documents_dir, extra_allowed=extra_dirs):
            log.debug(f"Stripped invalid download marker: {file_path}")
            return ""  # Silently remove — don't show ugly text to user
        if Path(file_path).exists():
            from urllib.parse import quote
            abs_path = str(Path(file_path).resolve()).replace("\\", "/")
            filename = Path(file_path).name
            encoded_path = quote(abs_path, safe="/:")
            return f"[{filename}](/gradio_api/file={encoded_path})"
        return f"({Path(file_path).name} — file not found)"
    return _DOWNLOAD_PATTERN.sub(_replace_download, text)


# ── Chat Handler ─────────────────────────────────────────────────────────


async def _async_chat(message: str) -> str:
    global current_session_id

    if not ctx.engine:
        return "System not initialized. Select a provider and click Initialize."

    if not message or not message.strip():
        return "Please enter a message."

    if not current_session_id:
        session = ctx.state_store.create_session(current_user_id)
        current_session_id = session.session_id

    full_response = ""
    tool_info = []

    try:
        async for event in ctx.engine.run_turn(
            session_id=current_session_id,
            user_id=current_user_id,
            user_message=message,
        ):
            if event.type == EventType.RESPONSE:
                full_response = event.data
            elif event.type == EventType.TOOL_CALL:
                for tc in event.data:
                    tool_info.append(f"**{tc['name']}**(`{tc['arguments'].get('query', '')[:60]}`)")
            elif event.type == EventType.ERROR:
                full_response = f"Error: {event.data}"
    except Exception as e:
        error_type = type(e).__name__
        log.error(f"Chat error: {error_type}: {e}")
        error_msg = str(e)
        if "401" in error_msg or "authentication" in error_msg.lower() or "api_key" in error_msg.lower():
            return "**Authentication error:** Invalid API key for the selected provider. Check your `.env` file."
        elif "connection" in error_msg.lower() or "connect" in error_msg.lower():
            return "**Connection error:** Cannot reach the LLM provider. Is it running?"
        elif "rate_limit" in error_msg.lower() or "429" in error_msg:
            return "**Rate limited:** Too many requests. Wait a moment and try again."
        elif "timeout" in error_msg.lower():
            return "**Timeout:** The LLM took too long to respond. Try a shorter query."
        else:
            return f"**Error ({error_type}):** {error_msg}"

    if tool_info:
        tool_header = "**Tools used:** " + " → ".join(tool_info) + "\n\n---\n\n"
        full_response = tool_header + full_response

    return full_response or "No response generated. Try rephrasing your question."


def chat_handler(message: str, history: list[dict]) -> list[dict]:
    """Non-streaming fallback (kept for safety — switch back if streaming breaks)."""
    response = _postprocess_for_gradio(_run_async(_async_chat(message)))

    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history


# ── Streaming Chat ────────────────────────────────────────────────────────

_STREAM_SENTINEL = object()


def _iter_async_gen(async_gen):
    """Bridge an async generator to a synchronous iterator via the persistent event loop."""
    loop = _get_event_loop()
    q = _queue_module.Queue()

    async def _consume():
        try:
            async for item in async_gen:
                q.put(item)
        except Exception as e:
            q.put(e)
        finally:
            q.put(_STREAM_SENTINEL)

    future = asyncio.run_coroutine_threadsafe(_consume(), loop)

    while True:
        item = q.get()
        if item is _STREAM_SENTINEL:
            break
        if isinstance(item, Exception):
            raise item
        yield item

    # Propagate any unhandled exception from the coroutine
    try:
        future.result(timeout=5)
    except Exception:
        pass  # already surfaced via the queue


def chat_handler_stream(message: str, history: list[dict]):
    """Streaming chat handler — yields (history, textbox_value) for real-time display.

    Clears the textbox on the very first yield so the user sees
    their message move into the chat bubble immediately.
    """
    if not ctx.engine:
        history = list(history or [])
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "System not initialized. Select a provider and click Initialize."})
        yield history, ""
        return

    if not message or not message.strip():
        yield history or [], ""
        return

    global current_session_id
    if not current_session_id:
        session = ctx.state_store.create_session(current_user_id)
        current_session_id = session.session_id

    history = list(history or [])
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})
    yield history, ""  # clear textbox + show user message immediately

    tool_info = []
    streaming_started = False

    try:
        for event in _iter_async_gen(
            ctx.engine.run_turn_stream(
                session_id=current_session_id,
                user_id=current_user_id,
                user_message=message,
            )
        ):
            if event.type == EventType.TOOL_CALL:
                for tc in event.data:
                    name = tc["name"]
                    query = tc["arguments"].get("query", "")[:60]
                    tool_info.append(f"**{name}**(`{query}`)")
                history[-1]["content"] = "Searching: " + ", ".join(tool_info) + " ..."
                yield history, ""

            elif event.type == EventType.TOOL_RESULT:
                pass

            elif event.type == EventType.TOKEN:
                if not streaming_started:
                    if tool_info:
                        header = "**Tools used:** " + " \u2192 ".join(tool_info) + "\n\n---\n\n"
                        history[-1]["content"] = header
                    else:
                        history[-1]["content"] = ""
                    streaming_started = True
                history[-1]["content"] += event.data
                yield history, ""

            elif event.type == EventType.RESPONSE:
                if not streaming_started:
                    prefix = ""
                    if tool_info:
                        prefix = "**Tools used:** " + " \u2192 ".join(tool_info) + "\n\n---\n\n"
                    history[-1]["content"] = prefix + _postprocess_for_gradio(event.data)
                    yield history, ""

            elif event.type == EventType.ERROR:
                history[-1]["content"] = f"**Error:** {event.data}"
                yield history, ""

    except Exception as e:
        error_type = type(e).__name__
        log.error(f"Chat error: {error_type}: {e}", exc_info=True)
        error_msg = str(e)
        if "401" in error_msg or "authentication" in error_msg.lower() or "api_key" in error_msg.lower():
            history[-1]["content"] = "**Authentication error:** Invalid API key. Check your `.env` file."
        elif "connection" in error_msg.lower() or "connect" in error_msg.lower():
            history[-1]["content"] = "**Connection error:** Cannot reach the LLM provider. Is it running?"
        elif "rate_limit" in error_msg.lower() or "429" in error_msg:
            history[-1]["content"] = "**Rate limited:** Too many requests. Wait a moment and try again."
        elif "timeout" in error_msg.lower():
            history[-1]["content"] = "**Timeout:** The LLM took too long to respond. Try a shorter query."
        else:
            history[-1]["content"] = f"**Error ({error_type}):** {error_msg}"
        yield history, ""
        return

    # Post-process download markers in streamed content
    if history and history[-1]["content"]:
        processed = _postprocess_for_gradio(history[-1]["content"])
        if processed != history[-1]["content"]:
            history[-1]["content"] = processed
            yield history, ""

    # Safety: if nothing was ever streamed or returned
    if not history[-1]["content"] or history[-1]["content"].endswith(" ..."):
        history[-1]["content"] = "No response generated. Try rephrasing your question."
        yield history, ""


# ── Direct RAG Mode (skip LLM probe) ─────────────────────────────────────


# ── Intent Classification ─────────────────────────────────────────────────
# ── Document Request Detection ────────────────────────────────────────
# Detects "send me X", "download X", "file bhejo" etc. so Direct RAG
# mode can route these to the agent engine (which has document_lookup tool).

_DOCUMENT_REQUEST_PATTERNS = [
    r"(send|give|share|forward|email)\s+(me\s+)?(the\s+)?.*?(file|document|pdf|doc|manual|book|report|brochure|guide)",
    r"(download|get)\s+(the\s+)?.*?(file|document|pdf|doc|manual|book|report|brochure|guide)",
    r"(file|document|pdf|manual|book|report|brochure|guide)\s+(bhejo|chahiye|de\s+do|send\s+karo|dedo)",
    r"(mujhe|hume)\s+.*?(file|document|pdf|manual|book|report|brochure|guide)",
    r"(can\s+i\s+(get|have|download)|i\s+need)\s+.*?(file|document|pdf|manual|book|report|brochure|guide)",
]

import re as _re
_DOCUMENT_REQUEST_RE = [_re.compile(p, _re.IGNORECASE) for p in _DOCUMENT_REQUEST_PATTERNS]


def _is_document_request(message: str) -> bool:
    """Detect if the user wants to download/receive a document file.

    These requests need the agent loop (document_lookup + permissions),
    not Direct RAG mode which only searches content.
    """
    text = message.strip()
    for pattern in _DOCUMENT_REQUEST_RE:
        if pattern.search(text):
            return True
    return False


# Fast heuristic classifier to distinguish conversational queries from
# knowledge-seeking queries. Avoids wasting RAG search on greetings,
# identity questions, math, etc.

_CONVERSATIONAL_PATTERNS = [
    # Greetings
    r"^(hi|hello|hey|howdy|yo|sup|hiya|good\s+(morning|afternoon|evening|night))[\s!.,?]*$",
    # Identity / meta questions about the assistant
    r"^who\s+are\s+you",
    r"^what\s+are\s+you",
    r"^what\s+is\s+your\s+name",
    r"^what\s+can\s+you\s+do",
    r"^how\s+do\s+you\s+work",
    r"^are\s+you\s+(a\s+)?(bot|ai|assistant|human|real)",
    # Gratitude / farewell
    r"^(thanks?|thank\s+you|thx|bye|goodbye|see\s+ya|later|cheers)[\s!.,?]*$",
    # Simple affirmations / reactions
    r"^(yes|no|ok|okay|sure|got\s+it|cool|nice|great|awesome|perfect)[\s!.,?]*$",
    # General knowledge not in documents
    r"^(what\s+time|what\s+day|what\s+date|what\s+year)\s+is\s+it",
    r"^(tell\s+me\s+a\s+joke|sing|write\s+a\s+poem|write\s+me)",
    # Math / calculation
    r"^(calculate|compute|what\s+is)\s+\d",
    # Follow-ups that reference conversation, not documents
    r"^(can\s+you\s+)?(explain|elaborate|clarify)\s+(that|this|more|further)",
    r"^what\s+did\s+(you|i)\s+(just\s+)?(say|mean|ask)",
]

import re as _re
_CONVERSATIONAL_RE = [_re.compile(p, _re.IGNORECASE) for p in _CONVERSATIONAL_PATTERNS]


def _is_conversational(message: str) -> bool:
    """Classify whether a message is conversational (no RAG needed).

    Returns True for greetings, identity questions, meta-questions, etc.
    Returns False for anything that might need document knowledge.
    """
    text = message.strip().rstrip("?!.,")

    # Very short messages (1-3 words) that aren't obviously knowledge queries
    # are likely conversational
    words = text.split()
    if len(words) <= 2:
        # But not if they look like a search query (nouns, technical terms)
        lower = text.lower()
        for pattern in _CONVERSATIONAL_RE:
            if pattern.search(lower):
                return True
        # Short but not matching patterns — could be a search term like
        # "ColBERT" or "chapter 5". Let RAG handle it.
        return False

    # Check against conversational patterns
    lower = message.strip().lower()
    for pattern in _CONVERSATIONAL_RE:
        if pattern.search(lower):
            return True

    return False


def _stream_conversational(message: str, history: list[dict]):
    """Handle a conversational (non-RAG) query by streaming directly from LLM."""
    from airrag.types import Message, Role

    system_msg = (
        "You are AirRAG, an intelligent document assistant. You can search through "
        "uploaded documents to answer questions. Right now the user is having a "
        "general conversation — respond naturally and helpfully. Be concise. "
        "If the user asks something that might be answered from their documents, "
        "suggest they ask a more specific question about their uploaded content."
    )

    # Include recent conversation history for context
    llm_messages = [Message(role=Role.SYSTEM, content=system_msg)]
    for h in (history or [])[-6:]:  # last 3 exchanges
        role = Role.USER if h["role"] == "user" else Role.ASSISTANT
        llm_messages.append(Message(role=role, content=h["content"]))
    llm_messages.append(Message(role=Role.USER, content=message))

    history[-1]["content"] = ""
    streaming_started = False

    for item in _iter_async_gen(ctx.llm_client.chat_stream(llm_messages)):
        if not streaming_started:
            streaming_started = True
        history[-1]["content"] += item
        yield history, ""

    # Persist the turn
    global current_session_id
    if current_session_id:
        ctx.state_store.add_turn(current_session_id, "user", message)
        ctx.state_store.add_turn(current_session_id, "assistant", history[-1]["content"])


def chat_handler_direct_rag(message: str, history: list[dict]):
    """Smart Direct RAG mode: classifies intent, then routes accordingly.

    Conversational queries → direct LLM (no RAG search)
    Knowledge queries → RAG search → LLM synthesis
    """
    if not ctx.engine:
        history = list(history or [])
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "System not initialized."})
        yield history, ""
        return

    if not message or not message.strip():
        yield history or [], ""
        return

    global current_session_id
    if not current_session_id:
        session = ctx.state_store.create_session(current_user_id)
        current_session_id = session.session_id

    history = list(history or [])
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})

    # ── Intent classification ──────────────────────────────────────────
    # Document requests need the agent loop (document_lookup tool + permissions)
    # Direct RAG cannot handle downloads — route to agent engine instead
    if _is_document_request(message):
        log.info(f"[direct-rag] Document request detected, routing to agent: {message[:80]}")
        yield from chat_handler_stream(message, history)
        return

    if _is_conversational(message):
        log.info(f"[direct-rag] Conversational query detected, skipping RAG: {message[:80]}")
        try:
            yield from _stream_conversational(message, history)
        except Exception as e:
            log.error(f"[direct-rag] Conversational error: {e}", exc_info=True)
            history[-1]["content"] = f"**Error:** {e}"
            yield history, ""
        return

    # ── Knowledge query → RAG search ───────────────────────────────────
    history[-1]["content"] = "Searching..."
    yield history, ""

    try:
        # Step 1: Run RAG search directly (no LLM probe)
        import time as _time
        t0 = _time.perf_counter()

        pipeline = ctx._bgem3_rag_pipeline or ctx._rag_pipeline
        if pipeline is None:
            history[-1]["content"] = "No RAG pipeline available. Initialize the system first."
            yield history, ""
            return

        rag_result = _run_async(asyncio.to_thread(pipeline.search, message))
        search_time = _time.perf_counter() - t0
        log.info(f"[direct-rag] Search completed in {search_time:.2f}s")

        if "No relevant information" in rag_result:
            history[-1]["content"] = rag_result
            yield history, ""
            return

        # Extract sources block for citation processing after LLM response
        from airrag.conversation.engine import ConversationEngine
        sources_block = ConversationEngine._extract_sources(rag_result)

        # Step 2: Build a single LLM call with context + query
        from airrag.types import Message, Role

        system_msg = (
            "You are AirRAG, an intelligent assistant. Use ONLY the provided context "
            "to answer the user's question. Include citation markers [1], [2], etc. "
            "from the context. Be concise and direct. "
            "Always include a **Sources:** section at the end with the citation references."
        )
        user_msg = f"Context from knowledge base:\n\n{rag_result}\n\n---\n\nUser question: {message}"

        messages = [
            Message(role=Role.SYSTEM, content=system_msg),
            Message(role=Role.USER, content=user_msg),
        ]

        # Step 3: Stream the LLM response with retry on overload
        history[-1]["content"] = f"**Direct RAG** (search: {search_time:.2f}s) — waiting for LLM...\n\n---\n\n"
        yield history, ""
        streaming_started = False
        max_retries = 2

        for attempt in range(max_retries + 1):
            try:
                for item in _iter_async_gen(ctx.llm_client.chat_stream(messages)):
                    if not streaming_started:
                        streaming_started = True
                        # Replace "waiting for LLM..." with clean header
                        history[-1]["content"] = f"**Direct RAG** (search: {search_time:.2f}s)\n\n---\n\n"
                    history[-1]["content"] += item
                    yield history, ""
                break  # success
            except Exception as stream_err:
                err_str = str(stream_err).lower()
                is_retryable = "overloaded" in err_str or "429" in err_str or "503" in err_str
                if not is_retryable or attempt == max_retries:
                    raise
                log.warning(f"[direct-rag] Retryable error (attempt {attempt + 1}): {stream_err}")
                import time as _time2
                _time2.sleep(1.0 * (attempt + 1))
                # Reset content for retry
                history[-1]["content"] = f"**Direct RAG** (search: {search_time:.2f}s) — retrying...\n\n---\n\n"
                streaming_started = False
                yield history, ""

        # Step 4: Make citations clickable using the engine's citation logic
        if ctx.engine and sources_block:
            final_content = history[-1]["content"]
            final_content = ctx.engine._ensure_sources(final_content, [sources_block])
            final_content = ctx.engine._make_sources_clickable(final_content)
            history[-1]["content"] = final_content
            yield history, ""

        # Step 5: Post-process download markers for Gradio
        if history and history[-1]["content"]:
            processed = _postprocess_for_gradio(history[-1]["content"])
            if processed != history[-1]["content"]:
                history[-1]["content"] = processed
                yield history, ""

        # Persist the turn
        if current_session_id:
            ctx.state_store.add_turn(current_session_id, "user", message)
            ctx.state_store.add_turn(current_session_id, "assistant", history[-1]["content"])

    except Exception as e:
        log.error(f"[direct-rag] Error: {e}", exc_info=True)
        history[-1]["content"] = f"**Error:** {e}"
        yield history, ""


# ── Session Management ───────────────────────────────────────────────────


def new_session() -> tuple[list, str]:
    global current_session_id
    if ctx.state_store:
        session = ctx.state_store.create_session(current_user_id)
        current_session_id = session.session_id
    else:
        current_session_id = None
    return [], get_session_list()


def load_session(session_id: str) -> tuple[list, str]:
    global current_session_id
    if not ctx.state_store or not session_id:
        return [], get_session_list()

    current_session_id = session_id.strip()
    turns = ctx.state_store.get_turns(session_id.strip())

    history = []
    for t in turns:
        if t.role in ("user", "assistant"):
            history.append({"role": t.role, "content": t.content})

    return history, get_session_list()


def get_session_list() -> str:
    if not ctx.state_store or not ctx.initialized:
        return "No sessions yet."
    try:
        sessions = ctx.state_store.list_sessions(current_user_id, limit=20)
    except (RuntimeError, Exception):
        return "No sessions yet."
    if not sessions:
        return "No sessions yet."
    lines = []
    for s in sessions:
        marker = " **(active)**" if s.session_id == current_session_id else ""
        title = s.title or "Untitled"
        lines.append(f"- `{s.session_id}` — {title}{marker}")
    return "\n".join(lines)


def delete_current_session() -> tuple[list, str]:
    global current_session_id
    if ctx.state_store and current_session_id:
        ctx.state_store.delete_session(current_session_id)
        current_session_id = None
    return [], get_session_list()


# ── Eval Tab ─────────────────────────────────────────────────────────────

EVAL_DATASETS_DIR = Path(__file__).parent.parent / "tests" / "eval" / "datasets"


def _list_eval_datasets() -> list[str]:
    """List available eval dataset JSON files."""
    if not EVAL_DATASETS_DIR.exists():
        return []
    return [f.name for f in sorted(EVAL_DATASETS_DIR.glob("*.json"))]


def _load_eval_questions(dataset_name: str, doc_filter: str = "") -> list[dict]:
    """Load questions from a dataset file, optionally filtering by ID prefix."""
    path = EVAL_DATASETS_DIR / dataset_name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    questions = data.get("questions", [])
    # Only answerable questions
    questions = [q for q in questions if q.get("is_answerable", True)]
    if doc_filter.strip():
        questions = [q for q in questions if q["id"].startswith(doc_filter.strip())]
    return questions


def load_eval_preview(dataset_name: str, doc_filter: str) -> str:
    """Load and preview eval questions."""
    if not dataset_name:
        return "Select a dataset first."
    questions = _load_eval_questions(dataset_name, doc_filter)
    if not questions:
        return "No matching questions found."
    lines = [f"**{len(questions)} answerable questions loaded:**\n"]
    for q in questions:
        lines.append(f"- **{q['id']}** [{q['category']}/{q['difficulty']}]: {q['question'][:80]}")
    return "\n".join(lines)


def _parse_judge_response(text: str) -> tuple[int, str]:
    """Extract score and reason from LLM judge output.

    Handles multiple formats:
    - Plain JSON: {"score": 5, "reason": "..."}
    - Markdown fenced: ```json\n{"score": 5}\n```
    - Fallback: regex for "score": N
    """
    import re

    # Strategy 1: Try direct JSON parse
    try:
        result = json.loads(text)
        return int(result["score"]), result.get("reason", "")
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        pass

    # Strategy 2: Extract JSON from markdown code block
    # Match ```json ... ``` or ``` ... ``` (greedy inner match)
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        try:
            result = json.loads(fence_match.group(1))
            return int(result["score"]), result.get("reason", "")
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            pass

    # Strategy 3: Find any JSON object in the text
    brace_match = re.search(r"\{[^{}]*\"score\"[^{}]*\}", text)
    if brace_match:
        try:
            result = json.loads(brace_match.group(0))
            return int(result["score"]), result.get("reason", "")
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            pass

    # Strategy 4: Regex for score value as last resort
    score_match = re.search(r"[\"']?score[\"']?\s*[:=]\s*(\d)", text)
    if score_match:
        return int(score_match.group(1)), f"Extracted from text: {text[:100]}"

    raise ValueError(f"Could not parse judge score from: {text[:200]}")


async def _eval_single_question(question: dict) -> dict:
    """Run a single question through RAG pipeline + LLM judge."""
    q_text = question["question"]
    ref_answer = question.get("reference_answer", "")
    q_id = question["id"]

    # Step 1: RAG search to get context
    rag_pipeline = ctx._rag_pipeline
    if not rag_pipeline:
        return {"id": q_id, "error": "RAG pipeline not initialized"}

    try:
        context = rag_pipeline.search(q_text, top_k=5)
    except Exception as e:
        return {"id": q_id, "error": f"RAG search failed: {e}"}

    # Step 2: LLM generates answer from context
    from airrag.types import Message, Role
    answer_messages = [
        Message(role=Role.SYSTEM, content=(
            "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
            "If the context doesn't contain enough information, say so. Be concise and accurate."
        )),
        Message(role=Role.USER, content=(
            f"Context:\n{context}\n\n"
            f"Question: {q_text}\n\n"
            "Answer:"
        )),
    ]

    try:
        answer_resp = await ctx.llm_client.chat(answer_messages, temperature=0.1, max_tokens=500)
        generated_answer = answer_resp.content.strip()
    except Exception as e:
        return {"id": q_id, "error": f"LLM answer failed: {e}"}

    # Step 3: LLM judges the answer
    judge_messages = [
        Message(role=Role.SYSTEM, content=(
            "You are an evaluation judge. Compare a generated answer against a reference answer "
            "for a given question. Score from 1-5:\n"
            "5 = Perfect: covers all key points from reference\n"
            "4 = Good: covers most key points, minor omissions\n"
            "3 = Partial: covers some key points but misses important ones\n"
            "2 = Poor: mostly wrong or very incomplete\n"
            "1 = Fail: completely wrong, irrelevant, or says 'not found' when answer exists\n\n"
            "Respond with ONLY a JSON object: {\"score\": N, \"reason\": \"brief explanation\"}"
        )),
        Message(role=Role.USER, content=(
            f"Question: {q_text}\n\n"
            f"Reference Answer: {ref_answer}\n\n"
            f"Generated Answer: {generated_answer}\n\n"
            "Judge the generated answer:"
        )),
    ]

    judge_raw = ""
    try:
        judge_resp = await ctx.llm_client.chat(judge_messages, temperature=0.0, max_tokens=200)
        judge_raw = judge_resp.content.strip()
        score, reason = _parse_judge_response(judge_raw)
    except Exception as exc:
        score = 0
        reason = f"Judge error: {exc}. Raw: {judge_raw[:100] if judge_raw else 'N/A'}"

    return {
        "id": q_id,
        "question": q_text,
        "category": question.get("category", ""),
        "difficulty": question.get("difficulty", ""),
        "generated_answer": generated_answer,
        "reference_answer": ref_answer,
        "score": score,
        "reason": reason,
        "verdict": "PASS" if score >= 3 else "FAIL",
    }


def _save_eval_results(dataset_name: str, results: list[dict]) -> None:
    """Save partial or complete eval results to JSON (survives interruption)."""
    report_dir = Path(__file__).parent.parent / "tests" / "eval" / "reports"
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / f"llm_eval_{dataset_name.replace('.json', '')}.json"

    scored = [r for r in results if "error" not in r]
    avg_score = sum(r["score"] for r in scored) / len(scored) if scored else 0
    pass_count = sum(1 for r in scored if r["verdict"] == "PASS") if scored else 0
    pass_rate = pass_count / len(scored) * 100 if scored else 0

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {"avg_score": avg_score, "pass_rate": pass_rate, "total": len(results)},
            "results": results,
        }, f, indent=2, ensure_ascii=False)


def _build_eval_display(results: list[dict]) -> tuple[str, str]:
    """Build summary + details markdown from results list."""
    scored = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]
    if scored:
        avg_score = sum(r["score"] for r in scored) / len(scored)
        pass_count = sum(1 for r in scored if r["verdict"] == "PASS")
        pass_rate = pass_count / len(scored) * 100
    else:
        avg_score = 0
        pass_rate = 0
        pass_count = 0

    # Category breakdown
    cats = {}
    for r in scored:
        cat = r.get("category", "unknown")
        cats.setdefault(cat, []).append(r["score"])

    summary_lines = [
        f"## Eval Results: {len(scored)} questions scored, {len(errors)} errors\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| **Avg Score** | **{avg_score:.2f} / 5** |",
        f"| **Pass Rate (>=3)** | **{pass_count}/{len(scored)} ({pass_rate:.0f}%)** |",
        f"| Errors | {len(errors)} |",
        f"\n### Per Category\n",
        f"| Category | Avg Score | Pass Rate |",
        f"|----------|-----------|-----------|",
    ]
    for cat, scores in sorted(cats.items()):
        cat_avg = sum(scores) / len(scores)
        cat_pass = sum(1 for s in scores if s >= 3) / len(scores) * 100
        summary_lines.append(f"| {cat} | {cat_avg:.2f} | {cat_pass:.0f}% |")

    summary = "\n".join(summary_lines)

    # Build detailed results table
    detail_lines = [
        "\n### Per Question\n",
        "| ID | Category | Score | Verdict | Reason |",
        "|----|----------|-------|---------|--------|",
    ]
    for r in results:
        if "error" in r:
            detail_lines.append(f"| {r['id']} | - | - | ERROR | {r['error'][:60]} |")
        else:
            detail_lines.append(
                f"| {r['id']} | {r['category']} | {r['score']}/5 | {r['verdict']} | {r['reason'][:80]} |"
            )

    details = "\n".join(detail_lines)
    return summary, details


def run_eval(dataset_name: str, doc_filter: str, progress=gr.Progress()) -> tuple[str, str]:
    """Run full eval: RAG search + LLM answer + LLM judge for each question.

    Saves results after EACH question so partial results survive interruption.
    """
    if not ctx.llm_client or not ctx._rag_pipeline:
        return "System not initialized. Click Initialize first.", ""

    questions = _load_eval_questions(dataset_name, doc_filter)
    if not questions:
        return "No questions to evaluate.", ""

    results = []
    progress(0, desc="Starting evaluation...")

    for i, q in enumerate(questions):
        progress((i + 0.5) / len(questions), desc=f"Evaluating {q['id']}...")
        try:
            result = _run_async(_eval_single_question(q), timeout=120)
            results.append(result)
        except Exception as e:
            results.append({"id": q["id"], "error": str(e), "score": 0, "verdict": "ERROR"})

        # Save after EACH question — partial results survive interruption
        _save_eval_results(dataset_name, results)
        progress((i + 1) / len(questions), desc=f"Done {i+1}/{len(questions)}")

    return _build_eval_display(results)


def load_last_results(dataset_name: str) -> tuple[str, str]:
    """Load and display results from the last eval run (including partial runs)."""
    report_path = Path(__file__).parent.parent / "tests" / "eval" / "reports" / f"llm_eval_{dataset_name.replace('.json', '')}.json"
    if not report_path.exists():
        return "No eval results found. Run eval first.", ""

    with open(report_path, encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        return "No results in file.", ""

    return _build_eval_display(results)


def show_failed_details(dataset_name: str) -> str:
    """Show detailed Q&A for failed questions from the last eval run."""
    report_path = Path(__file__).parent.parent / "tests" / "eval" / "reports" / f"llm_eval_{dataset_name.replace('.json', '')}.json"
    if not report_path.exists():
        return "No eval results found. Run eval first."

    with open(report_path, encoding="utf-8") as f:
        data = json.load(f)

    failures = [r for r in data["results"] if r.get("verdict") in ("FAIL", "ERROR")]
    if not failures:
        return "No failures! All questions passed."

    lines = [f"## {len(failures)} Failed Questions\n"]
    for r in failures:
        lines.append(f"### {r['id']} [{r.get('category', '?')}/{r.get('difficulty', '?')}]")
        lines.append(f"**Q:** {r.get('question', 'N/A')}\n")
        if "error" in r:
            lines.append(f"**Error:** {r['error']}\n")
        else:
            lines.append(f"**Generated:** {r.get('generated_answer', 'N/A')[:300]}\n")
            lines.append(f"**Reference:** {r.get('reference_answer', 'N/A')[:300]}\n")
            lines.append(f"**Score:** {r['score']}/5 — {r.get('reason', '')}\n")
        lines.append("---\n")

    return "\n".join(lines)


# ── Build UI ─────────────────────────────────────────────────────────────


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AirRAG-V2", theme=gr.themes.Soft()) as app:
        gr.Markdown("# AirRAG-V2 — Conversational Agent + RAG")

        with gr.Row():
            # Left sidebar
            with gr.Column(scale=1):
                gr.Markdown("### Settings")
                provider_dropdown = gr.Dropdown(
                    choices=["openai", "anthropic", "ollama", "local"],
                    value="openai",
                    label="LLM Provider",
                )
                ollama_model_dropdown = gr.Dropdown(
                    choices=[],
                    value=None,
                    label="Ollama Model",
                    visible=False,
                    allow_custom_value=True,
                    info="Select a model or type a custom name",
                )
                pipeline_radio = gr.Radio(
                    choices=[
                        "Base (Dense + BM25)",
                        "Full (Dense + Sparse + ColBERT)",
                    ],
                    value="Base (Dense + BM25)",
                    label="Retrieval Pipeline",
                )
                init_btn = gr.Button("Initialize", variant="primary")
                status_box = gr.Textbox(label="Status", interactive=False, lines=5)

                gr.Markdown("---")
                gr.Markdown("### Speed Optimizations")
                direct_rag_toggle = gr.Checkbox(
                    label="Direct RAG (skip LLM probe)",
                    value=False,
                    info="Bypass agent loop — search first, then synthesize. Saves ~2s per query.",
                )
                no_expansion_toggle = gr.Checkbox(
                    label="Disable semantic expansion",
                    value=False,
                    info="Skip LLM-based query rewriting. Saves ~1.5s per query.",
                )

                gr.Markdown("---")
                gr.Markdown("### Documents")
                file_upload = gr.File(
                    label="Upload Document",
                    file_types=[
                        ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
                        ".html", ".htm", ".md", ".txt",
                        ".png", ".jpg", ".jpeg", ".tiff", ".tif",
                        ".bmp", ".gif", ".webp",
                        ".tex", ".adoc", ".xml", ".json",
                        ".vtt",
                        ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac",
                        ".mp4", ".avi", ".mov", ".mkv",
                        ".doc", ".ppt", ".xls", ".rtf",
                        ".odt", ".ods", ".odp",
                    ],
                    type="filepath",
                )
                parser_dropdown = gr.Dropdown(
                    choices=[
                        "Auto-Select",
                        "Docling (OCR + Tables + Structure)",
                        "Marker (Fast GPU + OCR + Tables)",
                        "pdfplumber (Text-only, Faster)",
                    ],
                    value="Auto-Select",
                    label="Document Parser",
                )
                quality_dropdown = gr.Dropdown(
                    choices=[
                        "Fast (text + tables only)",
                        "Standard (+ OCR)",
                        "Full (+ image/chart descriptions)",
                    ],
                    value="Standard (+ OCR)",
                    label="Parse Quality (Docling only)",
                )
                upload_btn = gr.Button("Index Document", variant="secondary")
                upload_status = gr.Textbox(label="Upload Status", interactive=False, lines=2)
                doc_list_display = gr.Markdown("No documents indexed.")
                refresh_docs_btn = gr.Button("Refresh Doc List", size="sm")

                gr.Markdown("---")
                gr.Markdown("### Memory")
                memory_display = gr.Markdown("No memories stored yet.")
                refresh_memory_btn = gr.Button("Refresh Memories", size="sm")

                gr.Markdown("---")
                gr.Markdown("### Sessions")
                new_session_btn = gr.Button("New Session", variant="secondary")
                delete_session_btn = gr.Button("Delete Session", variant="stop", size="sm")

                session_id_input = gr.Textbox(label="Load Session ID", placeholder="sess_...")
                load_session_btn = gr.Button("Load Session", size="sm")
                session_list_display = gr.Markdown("No sessions yet.")

            # Main area with tabs
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Chat"):
                        chatbot = gr.Chatbot(
                            label="Chat",
                            height=600,
                            type="messages",
                            show_copy_button=True,
                        )
                        msg_input = gr.Textbox(
                            label="Message",
                            placeholder="Ask me anything about your documents...",
                            lines=2,
                            submit_btn=True,
                        )

                    with gr.Tab("Eval"):
                        gr.Markdown("### Pipeline Evaluation — AI Judge")
                        with gr.Row():
                            eval_dataset = gr.Dropdown(
                                choices=_list_eval_datasets(),
                                value="testing_questions.json" if "testing_questions.json" in _list_eval_datasets() else None,
                                label="Dataset",
                            )
                            eval_filter = gr.Textbox(
                                label="ID Filter (e.g. 'pa_')",
                                value="",
                                placeholder="Leave empty for all",
                            )
                        with gr.Row():
                            preview_btn = gr.Button("Preview Questions", size="sm")
                            run_eval_btn = gr.Button("Run Eval", variant="primary")
                            load_results_btn = gr.Button("Load Last Results", size="sm")
                            show_fails_btn = gr.Button("Show Failures", variant="secondary", size="sm")
                        eval_preview = gr.Markdown("Select a dataset and click Preview.")
                        eval_summary = gr.Markdown("")
                        eval_details = gr.Markdown("")

        # ── Event handlers ─────────────────────────────────────────────

        # Show/hide Ollama model dropdown and auto-detect models when provider changes
        def on_provider_change(provider: str):
            if provider == "ollama":
                # Use config base_url if available, otherwise default
                base_url = "http://localhost:11434"
                if ctx.config and hasattr(ctx.config.llm, "ollama"):
                    base_url = ctx.config.llm.ollama.base_url
                models = detect_ollama_models(base_url)
                if models:
                    return gr.update(visible=True, choices=models, value=models[0])
                return gr.update(
                    visible=True,
                    choices=[],
                    value=None,
                    info="No models found. Is Ollama running? Type a model name manually.",
                )
            return gr.update(visible=False, choices=[], value=None)

        provider_dropdown.change(
            fn=on_provider_change,
            inputs=[provider_dropdown],
            outputs=[ollama_model_dropdown],
        )

        init_btn.click(
            fn=sync_initialize,
            inputs=[provider_dropdown, pipeline_radio, ollama_model_dropdown],
            outputs=[status_box],
        ).then(
            fn=lambda: get_doc_list(), outputs=[doc_list_display]
        ).then(
            fn=lambda: get_session_list(), outputs=[session_list_display]
        ).then(
            fn=lambda: get_memory_info(), outputs=[memory_display]
        )

        upload_btn.click(
            fn=upload_document, inputs=[file_upload, parser_dropdown, quality_dropdown],
            outputs=[upload_status],
        ).then(
            fn=lambda: get_doc_list(), outputs=[doc_list_display]
        )

        refresh_docs_btn.click(fn=lambda: get_doc_list(), outputs=[doc_list_display])
        refresh_memory_btn.click(fn=lambda: get_memory_info(), outputs=[memory_display])

        # Toggle handlers for speed optimizations
        def on_direct_rag_toggle(enabled: bool):
            global _direct_rag_enabled
            _direct_rag_enabled = enabled
            log.info(f"Direct RAG mode: {'ON' if enabled else 'OFF'}")

        def on_expansion_toggle(disabled: bool):
            global _no_expansion_enabled
            _no_expansion_enabled = disabled
            # Update config and live pipeline expanders
            if ctx.config:
                ctx.config.query_expansion.enabled = not disabled
            # Disable/enable the live expander on the active RAG pipeline
            for pipeline in (ctx._bgem3_rag_pipeline, ctx._rag_pipeline):
                if pipeline and hasattr(pipeline, "_expander"):
                    if disabled:
                        pipeline._expander = None
                    elif ctx.config and ctx.config.query_expansion.enabled:
                        from airrag.retrieve.query_expander import KeywordQueryExpander
                        pipeline._expander = KeywordQueryExpander()
            # Disable/enable semantic expander too
            for pipeline in (ctx._bgem3_rag_pipeline, ctx._rag_pipeline):
                if pipeline and hasattr(pipeline, "_semantic_expander"):
                    if disabled:
                        pipeline._semantic_expander = None
            log.info(f"Query expansion: {'OFF' if disabled else 'ON'}")

        direct_rag_toggle.change(fn=on_direct_rag_toggle, inputs=[direct_rag_toggle])
        no_expansion_toggle.change(fn=on_expansion_toggle, inputs=[no_expansion_toggle])

        def chat_route(message: str, history: list[dict]):
            if _direct_rag_enabled:
                yield from chat_handler_direct_rag(message, history)
            else:
                yield from chat_handler_stream(message, history)

        msg_input.submit(
            fn=chat_route, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input],
        ).then(
            fn=lambda: get_session_list(), outputs=[session_list_display],
        ).then(
            fn=lambda: get_memory_info(), outputs=[memory_display],
        )

        new_session_btn.click(fn=new_session, outputs=[chatbot, session_list_display])
        delete_session_btn.click(fn=delete_current_session, outputs=[chatbot, session_list_display])
        load_session_btn.click(fn=load_session, inputs=[session_id_input], outputs=[chatbot, session_list_display])

        # Eval tab handlers
        preview_btn.click(fn=load_eval_preview, inputs=[eval_dataset, eval_filter], outputs=[eval_preview])
        run_eval_btn.click(fn=run_eval, inputs=[eval_dataset, eval_filter], outputs=[eval_summary, eval_details])
        load_results_btn.click(fn=load_last_results, inputs=[eval_dataset], outputs=[eval_summary, eval_details])
        show_fails_btn.click(fn=show_failed_details, inputs=[eval_dataset], outputs=[eval_details])

        app.load(fn=lambda: get_session_list(), outputs=[session_list_display])

    return app


# ── Main ─────────────────────────────────────────────────────────────────


def _collect_allowed_paths() -> list[str]:
    """Collect all directories containing indexed documents for Gradio file serving."""
    allowed = set()
    # Always include the archive directory
    docs_dir = Path("data/documents")
    docs_dir.mkdir(parents=True, exist_ok=True)
    allowed.add(str(docs_dir.resolve()))

    # Include directories of already-indexed documents
    try:
        import sqlite3
        db_path = Path("data/knowledge.db")
        if db_path.exists():
            conn = sqlite3.connect(str(db_path))
            rows = conn.execute("SELECT file_path FROM documents WHERE file_path IS NOT NULL").fetchall()
            conn.close()
            for (fp,) in rows:
                p = Path(fp)
                if p.exists():
                    allowed.add(str(p.parent.resolve()))
    except Exception:
        pass  # non-critical — citations just won't be clickable

    return list(allowed)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    allowed = _collect_allowed_paths()
    log.info(f"Gradio allowed_paths: {allowed}")

    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        allowed_paths=allowed,
    )


if __name__ == "__main__":
    main()
