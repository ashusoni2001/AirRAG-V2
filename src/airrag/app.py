"""Application context: single container for all shared resources.

Replaces the scattered global state in ui/app.py (8 globals) and
api/server.py (_state dict) with a typed, managed container.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from airrag.config import AirRAGConfig

log = logging.getLogger(__name__)


class ApplicationContext:
    """Holds all shared resources for the AirRAG application.

    Provides a single point of initialization and teardown.
    Thread-safe via write locks on stores.
    """

    def __init__(self):
        self.config: AirRAGConfig | None = None
        self.llm_client = None  # LLMClient
        self.state_store = None  # StateStore
        self.engine = None  # ConversationEngine
        self.knowledge_store = None  # KnowledgeStore
        self.embedder = None  # Embedder
        self.indexer = None  # Indexer
        self.memory_manager = None  # MemoryManager
        self._initialized = False
        self._rag_pipeline = None  # Shared RAGSearchPipeline
        self._graph_store = None  # GraphStore (knowledge graph)
        # Per-channel LLM provider support
        self._llm_pool: dict[str, "LLMClient"] = {}  # provider -> LLMClient
        self._channel_providers: dict[str, str] = {}  # channel -> provider name
        # BGEM3 full-capacity pipeline (separate flow)
        self._bgem3_store = None  # BGEM3Store
        self._bgem3_embedder = None  # BGEM3Embedder
        self._bgem3_indexer = None  # Indexer (uses BGEM3 embedder+store)
        self._bgem3_rag_pipeline = None  # BGEM3RAGSearchPipeline

    @property
    def initialized(self) -> bool:
        return self._initialized

    async def get_llm_for_channel(self, channel: str) -> "LLMClient":
        """Get the LLM client for a specific channel.

        Each channel can have its own provider (set via --provider command).
        Returns the channel-specific LLM, or the default if no override.
        """
        provider = self._channel_providers.get(channel)
        if not provider:
            return self.llm_client  # default

        if provider not in self._llm_pool:
            # Lazy-create a new LLM client for this provider
            from airrag.llm.client import LLMClient
            client = LLMClient(self.config)
            client._provider = provider  # override the provider
            await client.initialize()
            self._llm_pool[provider] = client
            log.info(f"Created LLM client for channel override: {channel} → {provider}")

        return self._llm_pool[provider]

    def set_channel_provider(self, channel: str, provider: str) -> str:
        """Set the LLM provider for a specific channel.

        Returns status message.
        """
        valid = ("openai", "anthropic", "ollama", "local")
        if provider not in valid:
            return f"Invalid provider '{provider}'. Valid: {', '.join(valid)}"

        self._channel_providers[channel] = provider
        log.info(f"Channel '{channel}' provider set to '{provider}'")
        return f"Provider switched to **{provider}** for this channel."

    def get_channel_provider(self, channel: str) -> str:
        """Get the current provider for a channel."""
        return self._channel_providers.get(channel, self.config.llm.provider if self.config else "unknown")

    async def initialize(self, provider: str, config_path: Path | None = None) -> str:
        """Initialize or reinitialize the full system.

        Returns a status string for display.
        """
        from airrag.conversation.engine import ConversationEngine
        from airrag.conversation.memory import MemoryManager
        from airrag.index.embedder import create_embedder
        from airrag.index.indexer import Indexer
        from airrag.llm.client import LLMClient
        from airrag.store.knowledge_store import KnowledgeStore
        from airrag.store.state_store import StateStore
        from airrag.tools.analyze import create_analyze_tool
        from airrag.tools.clarify import create_clarify_tool
        from airrag.tools.conversation_history import create_conversation_history_tool
        from airrag.tools.memory_recall import create_memory_recall_tool
        from airrag.tools.rag_search import RAGSearchPipeline, create_rag_search_tool

        # Load config — but don't overwrite if already set by caller
        # (e.g., UI sets bgem3.enabled before calling initialize)
        if self.config is None:
            if config_path and config_path.exists():
                self.config = AirRAGConfig.from_toml(config_path)
            else:
                self.config = AirRAGConfig.default()

        self.config.llm.provider = provider

        # Validate config invariants
        errors = self.config.validate()
        if errors:
            error_msg = "Config validation failed:\n  " + "\n  ".join(errors)
            log.error(error_msg)
            raise ValueError(error_msg)

        # Shutdown existing LLM client
        if self.llm_client:
            await self.llm_client.shutdown()

        # State store (persistent across provider switches)
        if self.state_store is None:
            self.state_store = StateStore(self.config.storage.state_db)
            self.state_store.connect()

        # LLM client
        self.llm_client = LLMClient(self.config)
        await self.llm_client.initialize()

        # Knowledge pipeline — heavy resources, create once.
        # When bgem3 is enabled, skip loading the base SentenceTransformer embedder
        # to avoid loading the same bge-m3 model twice on GPU (~2.1GB each).
        # The base KnowledgeStore + Indexer are still needed for the documents table
        # and base indexing, but use a CPU-only FastEmbed fallback for the embedder.
        if self.knowledge_store is None:
            self.knowledge_store = KnowledgeStore(self.config.storage.knowledge_db)

            if self.config.bgem3.enabled:
                # BGEM3 mode: use lightweight CPU embedder for base store operations
                # (memory similarity search, base indexing fallback).
                # The BGEM3Embedder handles GPU-accelerated encoding.
                self.embedder = create_embedder(
                    model_name=self.config.embedder.model_name,
                    device="cpu",
                    cache_dir=self.config.embedder.cache_dir,
                )
            else:
                self.embedder = create_embedder(
                    model_name=self.config.embedder.model_name,
                    device=self.config.embedder.device,
                    cache_dir=self.config.embedder.cache_dir,
                )

            self.knowledge_store.connect(embedding_dim=self.embedder.dimension)
            self.indexer = Indexer(self.config, self.knowledge_store, self.embedder)

            log.info(f"RAG pipeline initialized. Embedder dim={self.embedder.dimension}")
            doc_count = len(self.knowledge_store.list_documents())
            chunk_count = self.knowledge_store.count_chunks()
            log.info(f"Knowledge base: {doc_count} documents, {chunk_count} chunks")

        # Conversation engine — created AFTER knowledge_store so citations are clickable
        self.engine = ConversationEngine(
            self.config, self.llm_client, self.state_store,
            knowledge_store=self.knowledge_store,
        )

        # Memory manager (recreate on provider switch — needs current llm_client)
        self.memory_manager = MemoryManager(
            config=self.config.memory,
            state_store=self.state_store,
            embedder=self.embedder,
            llm=self.llm_client,
        )
        self.engine._memory_manager = self.memory_manager

        # Register tools — select pipeline based on bgem3.enabled
        if self.config.bgem3.enabled:
            rag_tool, analyze_tool = self._init_bgem3_pipeline()
        else:
            self._rag_pipeline = RAGSearchPipeline(
                self.config, self.knowledge_store, self.embedder, llm=self.llm_client,
            )
            rag_tool = create_rag_search_tool(
                self.config, self.knowledge_store, self.embedder, pipeline=self._rag_pipeline,
            )
            analyze_tool = create_analyze_tool(
                self.config, self.knowledge_store, self.embedder, pipeline=self._rag_pipeline,
            )
        memory_tool = create_memory_recall_tool(self.memory_manager, "default_user")
        history_tool = create_conversation_history_tool(self.state_store, "default_user")
        clarify_tool = create_clarify_tool()

        # Document lookup tool (permission-gated download links)
        from airrag.tools.document_lookup import create_document_lookup_tool
        doc_lookup_tool = create_document_lookup_tool(self.knowledge_store, self.state_store)

        # Knowledge graph (load from disk if exists)
        from airrag.graph.store import GraphStore
        if self._graph_store is None:
            kb_path = Path(self.config.storage.knowledge_db)
            graph_path = str(kb_path.parent / "knowledge_graph.json")
            self._graph_store = GraphStore(persist_path=graph_path)
            if self._graph_store.load():
                log.info(
                    f"Knowledge graph loaded: {self._graph_store.node_count} entities, "
                    f"{self._graph_store.edge_count} relationships"
                )

        # Determine if model has a small context window — reduce tools to
        # avoid overwhelming attention with too many tool definitions
        is_small_model = (
            self.llm_client.capabilities.max_context
            < self.config.conversation.small_model_context_threshold
        )
        if is_small_model:
            log.info(
                f"Small-model mode active (context={self.llm_client.capabilities.max_context}): "
                f"registering essential tools only (rag_search, document_lookup, ask_clarification)"
            )

        # Essential tools — always registered
        self.engine.register_tool(rag_tool)
        self.engine.register_tool(doc_lookup_tool)
        self.engine.register_tool(clarify_tool)

        # Non-essential tools — skipped for small-context models to reduce
        # tool definition token cost and improve tool-calling reliability
        if not is_small_model:
            self.engine.register_tool(analyze_tool)
            self.engine.register_tool(memory_tool)
            self.engine.register_tool(history_tool)
        else:
            log.info("Skipped tools for small model: analyze_data, memory_recall, conversation_history")

        # Only register graph_search if the graph has data (and model is large enough)
        if self._graph_store.node_count > 0 and not is_small_model:
            from airrag.tools.graph_search import create_graph_search_tool
            graph_tool = create_graph_search_tool(self._graph_store)
            self.engine.register_tool(graph_tool)

        self._initialized = True

        # Build status string
        tools_str = ", ".join(t.name for t in self.engine.available_tools) or "none"
        docs = self.knowledge_store.list_documents()
        mem_count = self.state_store.count_memories("default_user")

        log.info(f"Memories: {mem_count} active for user default_user")

        if self.config.bgem3.enabled:
            bgem3_chunks = self._bgem3_store.count_chunks() if self._bgem3_store else 0
            pipeline_info = (
                f"Pipeline: BGE-M3 Full (mode={self.config.bgem3.retrieval_mode}, "
                f"colbert={self.config.bgem3.colbert_dim}d)"
            )
            chunks_info = f"Knowledge base: {len(docs)} docs, {bgem3_chunks} chunks (m3)"
        else:
            base_chunks = self.knowledge_store.count_chunks()
            pipeline_info = "Pipeline: Base (Dense + BM25)"
            chunks_info = f"Knowledge base: {len(docs)} docs, {base_chunks} chunks"

        return (
            f"Provider: {provider} / {self.llm_client.model_id}\n"
            f"{self.llm_client.capabilities.summary()}\n"
            f"{pipeline_info}\n"
            f"Tools: {tools_str}\n"
            f"{chunks_info}"
        )

    def _init_bgem3_pipeline(self):
        """Initialize the BGE-M3 full-capacity pipeline.

        Creates separate embedder, store, and indexer for the M3 flow.
        Returns (rag_tool, analyze_tool) for tool registration.
        """
        from airrag.index.bgem3_embedder import BGEM3Embedder
        from airrag.store.bgem3_store import BGEM3Store
        from airrag.tools.bgem3_rag_search import (
            BGEM3RAGSearchPipeline,
            create_bgem3_analyze_tool as _create_bgem3_analyze_tool,
            create_bgem3_rag_search_tool,
        )

        cfg = self.config.bgem3

        # Create BGEM3 embedder (separate from base SentenceTransformerEmbedder)
        if self._bgem3_embedder is None:
            self._bgem3_embedder = BGEM3Embedder(
                model_name=self.config.embedder.model_name,
                colbert_dim=cfg.colbert_dim,
                use_fp16=cfg.use_fp16,
                batch_size=cfg.batch_size,
            )

        # Create BGEM3 store (separate LanceDB table)
        if self._bgem3_store is None:
            self._bgem3_store = BGEM3Store(
                db_path=self.config.storage.knowledge_db,
                colbert_dim=cfg.colbert_dim,
            )
            self._bgem3_store.connect(
                embedding_dim=self._bgem3_embedder.dimension,
            )

        # Create BGEM3 indexer (reuses existing Indexer with bgem3 embedder)
        # Note: The Indexer uses the Embedder protocol (embed_texts/embed_query).
        # BGEM3Embedder does not conform to this protocol directly — we need
        # a dedicated BGEM3Indexer. For now, indexing is handled separately
        # via the UI/API layer which calls bgem3-specific indexing logic.

        # Create BGEM3 RAG pipeline
        stages = cfg.stages
        self._bgem3_rag_pipeline = BGEM3RAGSearchPipeline(
            config=self.config,
            store=self._bgem3_store,
            embedder=self._bgem3_embedder,
            retrieval_mode=cfg.retrieval_mode,
            stage1_top_k=stages.stage1_top_k,
            colbert_rerank=stages.colbert_rerank,
            colbert_top_k=stages.colbert_top_k,
            crossencoder_rerank=stages.crossencoder_rerank,
        )

        rag_tool = create_bgem3_rag_search_tool(
            config=self.config,
            store=self._bgem3_store,
            embedder=self._bgem3_embedder,
            pipeline=self._bgem3_rag_pipeline,
        )

        # Create analyze_data tool using the BGEM3 pipeline's search
        analyze_tool = _create_bgem3_analyze_tool(
            self.config, self._bgem3_rag_pipeline,
        )

        bgem3_chunks = self._bgem3_store.count_chunks()
        log.info(
            f"BGEM3 pipeline initialized: mode={cfg.retrieval_mode}, "
            f"colbert_dim={cfg.colbert_dim}, chunks={bgem3_chunks}"
        )

        return rag_tool, analyze_tool

    async def shutdown(self) -> None:
        """Clean teardown of all resources."""
        if self.llm_client:
            await self.llm_client.shutdown()
            self.llm_client = None
        if self._bgem3_store:
            self._bgem3_store.close()
            self._bgem3_store = None
        self._bgem3_embedder = None
        self._bgem3_indexer = None
        self._bgem3_rag_pipeline = None
        if self.knowledge_store:
            self.knowledge_store.close()
            self.knowledge_store = None
        if self.state_store:
            self.state_store.close()
            self.state_store = None
        self.engine = None
        self.embedder = None
        self.indexer = None
        self.memory_manager = None
        self._rag_pipeline = None
        if self._graph_store:
            self._graph_store.save()  # persist any in-memory changes
            self._graph_store = None
        self._initialized = False
        log.info("Application shutdown complete")
