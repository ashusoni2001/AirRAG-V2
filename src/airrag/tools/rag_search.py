"""RAG search tool: wraps the hybrid retrieval pipeline for the agent.

V2: Added citation tracking and LLM query rewriting support.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ToolDef
from airrag.index.embedder import Embedder
from airrag.retrieve.citations import CitationSet
from airrag.retrieve.query_expander import KeywordQueryExpander
from airrag.retrieve.reranker import create_reranker
from airrag.retrieve.retriever import HybridRetriever
from airrag.store.knowledge_store import KnowledgeStore

log = logging.getLogger(__name__)


class RAGSearchPipeline:
    """Encapsulates the full retrieval pipeline: expand -> embed -> retrieve -> rerank -> cite."""

    def __init__(
        self,
        config: AirRAGConfig,
        store: KnowledgeStore,
        embedder: Embedder,
    ):
        self._config = config
        self._store = store
        self._embedder = embedder
        self._retriever = HybridRetriever(store, config.retriever)
        self._expander = KeywordQueryExpander() if config.query_expansion.enabled else None
        self._reranker = create_reranker(config.reranker)

    def search(self, query: str, top_k: int = 5) -> str:
        """Run the full RAG retrieval pipeline. Returns formatted results with citations."""
        log.info(f"RAG search: query='{query[:80]}', top_k={top_k}")

        # 1. Query expansion
        variants = [query]
        if self._expander:
            variants = self._expander.expand(query)
            log.debug(f"Query expanded to {len(variants)} variants")

        # 2–3. Multi-query retrieval with per-variant embeddings + RRF fusion
        all_results = []
        for variant in variants:
            variant_embedding = self._embedder.embed_query(variant)
            results = self._retriever.retrieve(
                variant, variant_embedding, top_k=self._config.retriever.rerank_top_k,
            )
            all_results.extend(results)

        log.info(f"Retrieval returned {len(all_results)} raw results")

        # Deduplicate by chunk ID, keep best score
        seen = {}
        for rc in all_results:
            if rc.chunk.id not in seen or rc.score > seen[rc.chunk.id].score:
                seen[rc.chunk.id] = rc
        deduped = sorted(seen.values(), key=lambda x: x.score, reverse=True)

        log.info(f"After dedup: {len(deduped)} unique chunks")

        # 4. Rerank
        reranked = self._reranker.rerank(
            query, deduped, top_k=self._config.retriever.final_top_k,
        )

        # Filter by minimum relevance score
        min_score = getattr(self._config.retriever, 'min_relevance_score', 0.1)
        reranked = [rc for rc in reranked if rc.score >= min_score]

        log.info(f"After rerank: {len(reranked)} chunks (min_score={min_score})")

        if not reranked:
            log.warning(f"RAG search found nothing for: '{query[:80]}'")
            return "No relevant information found in the knowledge base."

        # 5. Format results with citation markers
        citations = CitationSet()
        context = citations.format_context_with_citations(reranked)

        # Append citation references
        references = citations.format_references()
        return f"{context}\n\n{references}"


def create_rag_search_tool(
    config: AirRAGConfig,
    store: KnowledgeStore,
    embedder: Embedder,
    pipeline: RAGSearchPipeline | None = None,
) -> ToolDef:
    """Create the rag_search tool for the agent."""
    if pipeline is None:
        pipeline = RAGSearchPipeline(config, store, embedder)

    async def handler(query: str, top_k: int = 5, **kwargs) -> str:
        return await asyncio.to_thread(pipeline.search, query, top_k)

    return ToolDef(
        name="rag_search",
        description=(
            "Search the knowledge base for information relevant to a query. "
            "Use this tool when you need to find facts, data, or details from "
            "indexed documents. Returns text chunks with citation markers [1], [2], etc. "
            "Reference these citations in your response for attribution."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Be specific and include key terms.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default: 5)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )
