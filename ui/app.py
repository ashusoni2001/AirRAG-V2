"""AirRAG-V2 Gradio Chat UI.

Uses ApplicationContext for shared state (no module-level globals).
Persistent asyncio event loop thread (no asyncio.run() per message).
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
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
current_user_id: str = "default_user"


# ── Initialization ───────────────────────────────────────────────────────


def sync_initialize(provider: str) -> str:
    """Initialize the system with the given provider."""
    try:
        config_path = Path(__file__).parent.parent / "airrag.toml"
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

        doc = ctx.indexer.index_document(
            file_path, parser_backend=backend, parser_quality=quality,
        )

        if doc.num_chunks == 0:
            return (
                f"Warning: {doc.filename} was indexed but produced 0 chunks.\n"
                f"The file may be empty, encrypted, or in an unsupported format."
            )

        return (
            f"Indexed: {doc.filename}\n"
            f"  Parser: {parser_backend} | Quality: {parser_quality} | "
            f"Type: {doc.file_type} | Pages: {doc.num_pages} | "
            f"Chunks: {doc.num_chunks} | Size: {doc.size_bytes:,} bytes"
        )
    except ValueError as e:
        return f"Unsupported file: {str(e)}"
    except Exception as e:
        log.error(f"Upload failed: {e}", exc_info=True)
        return f"Error: {type(e).__name__}: {str(e)}"


def get_doc_list() -> str:
    if not ctx.knowledge_store:
        return "No documents indexed."
    docs = ctx.knowledge_store.list_documents()
    if not docs:
        return "No documents indexed."
    lines = []
    for d in docs:
        lines.append(f"- **{d.filename}** ({d.file_type}) — {d.num_chunks} chunks, {d.num_pages} pages")
    return "\n".join(lines)


# ── Memory Indicator ─────────────────────────────────────────────────────


def get_memory_info() -> str:
    if not ctx.state_store:
        return "Memory: not initialized"
    count = ctx.state_store.count_memories(current_user_id)
    if count == 0:
        return "No memories stored yet."
    memories = ctx.state_store.get_memories(current_user_id, active_only=True, limit=10)
    lines = [f"**{count} active memories:**"]
    for m in memories:
        lines.append(f"- [{m.category}] {m.fact}")
    if count > 10:
        lines.append(f"_...and {count - 10} more_")
    return "\n".join(lines)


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
    response = _run_async(_async_chat(message))

    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history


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
    if not ctx.state_store:
        return "No sessions yet."
    sessions = ctx.state_store.list_sessions(current_user_id, limit=20)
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


# ── Build UI ─────────────────────────────────────────────────────────────


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AirRAG-V2") as app:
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
                init_btn = gr.Button("Initialize", variant="primary")
                status_box = gr.Textbox(label="Status", interactive=False, lines=4)

                gr.Markdown("---")
                gr.Markdown("### Documents")
                file_upload = gr.File(
                    label="Upload Document",
                    file_types=[
                        ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
                        ".html", ".htm", ".md", ".txt",
                        ".png", ".jpg", ".jpeg", ".tiff", ".bmp",
                        ".tex", ".adoc", ".xml", ".json",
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

            # Main chat area
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=600,
                )
                msg_input = gr.Textbox(
                    label="Message",
                    placeholder="Ask me anything about your documents...",
                    lines=2,
                    submit_btn=True,
                )

        # ── Event handlers ─────────────────────────────────────────────

        init_btn.click(fn=sync_initialize, inputs=[provider_dropdown], outputs=[status_box]).then(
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

        msg_input.submit(
            fn=chat_handler, inputs=[msg_input, chatbot], outputs=[chatbot],
        ).then(
            fn=lambda: "", outputs=[msg_input],
        ).then(
            fn=lambda: get_session_list(), outputs=[session_list_display],
        ).then(
            fn=lambda: get_memory_info(), outputs=[memory_display],
        )

        new_session_btn.click(fn=new_session, outputs=[chatbot, session_list_display])
        delete_session_btn.click(fn=delete_current_session, outputs=[chatbot, session_list_display])
        load_session_btn.click(fn=load_session, inputs=[session_id_input], outputs=[chatbot, session_list_display])

        app.load(fn=lambda: get_session_list(), outputs=[session_list_display])

    return app


# ── Main ─────────────────────────────────────────────────────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
