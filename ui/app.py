"""AirRAG-V2 Gradio Chat UI.

Phase 1: Chat with persistent sessions, provider switching.
Phase 2: Document upload, source citations, RAG tools.
Phase 3: Memory indicators.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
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

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ConversationEngine, EventType
from airrag.llm.client import LLMClient
from airrag.store.state_store import StateStore

log = logging.getLogger(__name__)

# ── Global State ───────────────────────────────────────────────────────────

config: AirRAGConfig | None = None
llm_client: LLMClient | None = None
state_store: StateStore | None = None
engine: ConversationEngine | None = None
knowledge_store = None  # KnowledgeStore (lazy import)
embedder = None  # FastEmbedEmbedder (lazy import)
indexer_instance = None  # Indexer (lazy import)
memory_manager = None  # MemoryManager (lazy import)
current_session_id: str | None = None
current_user_id: str = "default_user"


# ── Initialization ─────────────────────────────────────────────────────────


def _init_knowledge_pipeline():
    """Initialize the RAG pipeline components (knowledge store, embedder, indexer, tools, memory).

    Safe to call multiple times — heavy resources (embedder, knowledge store) are
    only created once. Tools and memory manager are re-registered on the current
    engine every time, so provider switches work correctly.
    """
    global knowledge_store, embedder, indexer_instance, memory_manager

    from airrag.conversation.memory import MemoryManager
    from airrag.index.embedder import create_embedder
    from airrag.index.indexer import Indexer
    from airrag.store.knowledge_store import KnowledgeStore
    from airrag.tools.analyze import create_analyze_tool
    from airrag.tools.clarify import create_clarify_tool
    from airrag.tools.memory_recall import create_memory_recall_tool
    from airrag.tools.rag_search import RAGSearchPipeline, create_rag_search_tool

    # Heavy resources — only create once
    if knowledge_store is None:
        knowledge_store = KnowledgeStore(config.storage.knowledge_db)

        embedder = create_embedder(
            model_name=config.embedder.model_name,
            device=config.embedder.device,
            cache_dir=config.embedder.cache_dir,
        )

        knowledge_store.connect(embedding_dim=embedder.dimension)
        indexer_instance = Indexer(config, knowledge_store, embedder)

        log.info(f"RAG pipeline initialized. Embedder dim={embedder.dimension}")
        doc_count = len(knowledge_store.list_documents())
        chunk_count = knowledge_store.count_chunks()
        log.info(f"Knowledge base: {doc_count} documents, {chunk_count} chunks")

    # Memory manager — recreate on provider switch (needs current llm_client)
    memory_manager = MemoryManager(
        config=config.memory,
        state_store=state_store,
        embedder=embedder,
        llm=llm_client,
    )
    engine._memory_manager = memory_manager

    # Register tools on current engine (always, even on provider switch)
    # Share ONE pipeline between rag_search and analyze_data (single reranker on GPU)
    shared_pipeline = RAGSearchPipeline(config, knowledge_store, embedder)
    rag_tool = create_rag_search_tool(config, knowledge_store, embedder, pipeline=shared_pipeline)
    analyze_tool = create_analyze_tool(config, knowledge_store, embedder, pipeline=shared_pipeline)
    memory_tool = create_memory_recall_tool(memory_manager, current_user_id)
    clarify_tool = create_clarify_tool()

    engine.register_tool(rag_tool)
    engine.register_tool(analyze_tool)
    engine.register_tool(memory_tool)
    engine.register_tool(clarify_tool)

    mem_count = state_store.count_memories(current_user_id)
    log.info(f"Memories: {mem_count} active for user {current_user_id}")


async def initialize_system(provider: str) -> str:
    """Initialize or reinitialize with a given provider."""
    global config, llm_client, state_store, engine

    config_path = Path(__file__).parent.parent / "airrag.toml"
    if config_path.exists():
        config = AirRAGConfig.from_toml(config_path)
    else:
        config = AirRAGConfig.default()

    config.llm.provider = provider

    # Shutdown existing client
    if llm_client:
        await llm_client.shutdown()

    # State store (persistent)
    if not state_store:
        state_store = StateStore(config.storage.state_db)
        state_store.connect()

    # LLM client
    llm_client = LLMClient(config)
    await llm_client.initialize()

    # Conversation engine
    engine = ConversationEngine(config, llm_client, state_store)

    # Initialize RAG pipeline + register tools
    _init_knowledge_pipeline()

    tools_str = ", ".join(t.name for t in engine.available_tools) or "none"
    docs = knowledge_store.list_documents() if knowledge_store else []
    chunks = knowledge_store.count_chunks() if knowledge_store else 0

    status = (
        f"Provider: {provider} / {llm_client.model_id}\n"
        f"{llm_client.capabilities.summary()}\n"
        f"Tools: {tools_str}\n"
        f"Knowledge base: {len(docs)} docs, {chunks} chunks"
    )
    return status


def sync_initialize(provider: str) -> str:
    import concurrent.futures
    try:
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, initialize_system(provider)).result()
    except Exception as e:
        error_msg = str(e)
        log.error(f"Initialize failed: {e}", exc_info=True)
        if "401" in error_msg or "authentication" in error_msg.lower():
            return f"FAILED: Invalid API key for {provider}. Check your .env file."
        elif "connection" in error_msg.lower() or "connect" in error_msg.lower():
            return f"FAILED: Cannot connect to {provider}. Is it running?"
        else:
            return f"FAILED: {type(e).__name__}: {error_msg}"


# ── Document Upload ────────────────────────────────────────────────────────


def upload_document(
    file, parser_backend: str = "Auto-Select", parser_quality: str = "Standard",
) -> str:
    """Handle document upload and indexing."""
    if not indexer_instance:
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

    # Map UI label to quality value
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

        doc = indexer_instance.index_document(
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
    """Get formatted document list."""
    if not knowledge_store:
        return "No documents indexed."
    docs = knowledge_store.list_documents()
    if not docs:
        return "No documents indexed."
    lines = []
    for d in docs:
        lines.append(f"- **{d.filename}** ({d.file_type}) — {d.num_chunks} chunks, {d.num_pages} pages")
    return "\n".join(lines)


# ── Memory Indicator ──────────────────────────────────────────────────────


def get_memory_info() -> str:
    """Get formatted memory status for the UI."""
    if not state_store:
        return "Memory: not initialized"
    count = state_store.count_memories(current_user_id)
    if count == 0:
        return "No memories stored yet."
    memories = state_store.get_memories(current_user_id, active_only=True, limit=10)
    lines = [f"**{count} active memories:**"]
    for m in memories:
        lines.append(f"- [{m.category}] {m.fact}")
    if count > 10:
        lines.append(f"_...and {count - 10} more_")
    return "\n".join(lines)


# ── Chat Handler ───────────────────────────────────────────────────────────


async def async_chat(message: str, history: list[dict]) -> str:
    global current_session_id

    if not engine:
        return "System not initialized. Select a provider and click Initialize."

    if not message or not message.strip():
        return "Please enter a message."

    if not current_session_id:
        session = state_store.create_session(current_user_id)
        current_session_id = session.session_id

    full_response = ""
    tool_info = []

    try:
        async for event in engine.run_turn(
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
        # User-friendly error messages
        error_msg = str(e)
        if "401" in error_msg or "authentication" in error_msg.lower() or "api_key" in error_msg.lower():
            return f"**Authentication error:** Invalid API key for the selected provider. Check your `.env` file."
        elif "connection" in error_msg.lower() or "connect" in error_msg.lower():
            return f"**Connection error:** Cannot reach the LLM provider. Is it running?"
        elif "rate_limit" in error_msg.lower() or "429" in error_msg:
            return f"**Rate limited:** Too many requests. Wait a moment and try again."
        elif "timeout" in error_msg.lower():
            return f"**Timeout:** The LLM took too long to respond. Try a shorter query."
        else:
            return f"**Error ({error_type}):** {error_msg}"

    # Prepend tool usage info if tools were called
    if tool_info:
        tool_header = "**Tools used:** " + " → ".join(tool_info) + "\n\n---\n\n"
        full_response = tool_header + full_response

    return full_response or "No response generated. Try rephrasing your question."


def chat_handler(message: str, history: list[dict]) -> list[dict]:
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor() as pool:
        response = pool.submit(asyncio.run, async_chat(message, history)).result()

    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history


# ── Session Management ─────────────────────────────────────────────────────


def new_session() -> tuple[list, str]:
    global current_session_id
    if state_store:
        session = state_store.create_session(current_user_id)
        current_session_id = session.session_id
    else:
        current_session_id = None
    return [], get_session_list()


def load_session(session_id: str) -> tuple[list, str]:
    global current_session_id
    if not state_store or not session_id:
        return [], get_session_list()

    current_session_id = session_id.strip()
    turns = state_store.get_turns(session_id.strip())

    history = []
    for t in turns:
        if t.role in ("user", "assistant"):
            history.append({"role": t.role, "content": t.content})

    return history, get_session_list()


def get_session_list() -> str:
    if not state_store:
        return "No sessions yet."
    sessions = state_store.list_sessions(current_user_id, limit=20)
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
    if state_store and current_session_id:
        state_store.delete_session(current_session_id)
        current_session_id = None
    return [], get_session_list()


# ── Build UI ───────────────────────────────────────────────────────────────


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


# ── Main ───────────────────────────────────────────────────────────────────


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
