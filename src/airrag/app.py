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

    @property
    def initialized(self) -> bool:
        return self._initialized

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

        # Load config
        if config_path and config_path.exists():
            self.config = AirRAGConfig.from_toml(config_path)
        elif self.config is None:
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

        # Conversation engine
        self.engine = ConversationEngine(self.config, self.llm_client, self.state_store)

        # Knowledge pipeline — heavy resources, create once
        if self.knowledge_store is None:
            self.knowledge_store = KnowledgeStore(self.config.storage.knowledge_db)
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

        # Memory manager (recreate on provider switch — needs current llm_client)
        self.memory_manager = MemoryManager(
            config=self.config.memory,
            state_store=self.state_store,
            embedder=self.embedder,
            llm=self.llm_client,
        )
        self.engine._memory_manager = self.memory_manager

        # Register tools — shared pipeline (single reranker + optional semantic expansion)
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

        self.engine.register_tool(rag_tool)
        self.engine.register_tool(analyze_tool)
        self.engine.register_tool(memory_tool)
        self.engine.register_tool(history_tool)
        self.engine.register_tool(clarify_tool)

        self._initialized = True

        # Build status string
        tools_str = ", ".join(t.name for t in self.engine.available_tools) or "none"
        docs = self.knowledge_store.list_documents()
        chunks = self.knowledge_store.count_chunks()
        mem_count = self.state_store.count_memories("default_user")

        log.info(f"Memories: {mem_count} active for user default_user")

        return (
            f"Provider: {provider} / {self.llm_client.model_id}\n"
            f"{self.llm_client.capabilities.summary()}\n"
            f"Tools: {tools_str}\n"
            f"Knowledge base: {len(docs)} docs, {chunks} chunks"
        )

    async def shutdown(self) -> None:
        """Clean teardown of all resources."""
        if self.llm_client:
            await self.llm_client.shutdown()
            self.llm_client = None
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
        self._initialized = False
        log.info("Application shutdown complete")
