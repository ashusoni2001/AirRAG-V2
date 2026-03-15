"""RAG search tool: wraps the hybrid retrieval pipeline for the agent.

V2: Added citation tracking and LLM query rewriting support.
"""

from __future__ import annotations

import asyncio
import logging

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ToolDef
from airrag.index.embedder import Embedder
from airrag.retrieve.citations import CitationSet
from airrag.retrieve.query_expander import KeywordQueryExpander
from airrag.retrieve.reranker import create_reranker
from airrag.retrieve.retriever import HybridRetriever
from airrag.retrieve.semantic_expander import SemanticQueryExpander
from airrag.store.knowledge_store import KnowledgeStore

log = logging.getLogger(__name__)


class RAGSearchPipeline:
    """Encapsulates the full retrieval pipeline: expand -> embed -> retrieve -> rerank -> cite."""

    def __init__(
        self,
        config: AirRAGConfig,
        store: KnowledgeStore,
        embedder: Embedder,
        llm: "LLMClient | None" = None,
    ):
        self._config = config
        self._store = store
        self._embedder = embedder
        self._retriever = HybridRetriever(store, config.retriever)
        self._expander = KeywordQueryExpander() if config.query_expansion.enabled else None
        self._reranker = create_reranker(config.reranker)

        # Semantic expansion (LLM-based) — only when mode is "semantic" or "both"
        self._semantic_expander: SemanticQueryExpander | None = None
        expansion_mode = config.query_expansion.mode
        if config.query_expansion.enabled and expansion_mode in ("semantic", "both") and llm:
            self._semantic_expander = SemanticQueryExpander(
                llm, num_rewrites=config.query_expansion.max_variants,
            )
            log.info(f"Semantic query expansion enabled (mode={expansion_mode})")

    async def expand_semantic(self, query: str) -> list[str]:
        """Run semantic expansion in the async layer (safe for shared httpx client)."""
        if not self._semantic_expander:
            return []
        try:
            return await self._semantic_expander.expand(query)
        except Exception as e:
            log.warning(f"Semantic expansion failed: {e}")
            return []

    def search(
        self,
        query: str,
        top_k: int = 5,
        collection: str | None = None,
        semantic_variants: list[str] | None = None,
    ) -> str:
        """Run the full RAG retrieval pipeline. Returns formatted results with citations."""
        log.info(f"RAG search: query='{query[:80]}', top_k={top_k}, collection={collection}")

        # 0. Cache lookup — skip the entire pipeline for near-identical queries
        cache_cfg = self._config.cache
        query_embedding = None
        if cache_cfg.enabled:
            query_embedding = self._embedder.embed_query(query)
            cached = self._store.get_cached_response(
                query_embedding,
                threshold=cache_cfg.similarity_threshold,
                model_id=self._embedder._model_name if hasattr(self._embedder, '_model_name') else "",
            )
            if cached is not None:
                log.info(f"Cache HIT for query: '{query[:60]}' (threshold={cache_cfg.similarity_threshold})")
                return cached
            else:
                log.info(f"Cache MISS for query: '{query[:60]}' (0 similar entries above {cache_cfg.similarity_threshold})")

        # 1. Query expansion (keyword + optional semantic)
        variants = [query]
        if self._expander:
            variants = self._expander.expand(query)
            log.debug(f"Keyword expansion: {len(variants)} variants")

        # Merge pre-computed semantic variants (expanded in async layer)
        if semantic_variants:
            existing = {v.lower().strip() for v in variants}
            for sv in semantic_variants[1:]:  # skip first (original query)
                if sv.lower().strip() not in existing:
                    variants.append(sv)
                    existing.add(sv.lower().strip())
            log.debug(f"After semantic expansion: {len(variants)} total variants")

        # 2–3. Multi-query retrieval with per-variant embeddings + RRF fusion
        all_results = []
        for variant in variants:
            # Reuse the embedding we already computed for cache lookup
            if query_embedding is not None and variant == query:
                variant_embedding = query_embedding
            else:
                variant_embedding = self._embedder.embed_query(variant)
            results = self._retriever.retrieve(
                variant, variant_embedding, top_k=self._config.retriever.rerank_top_k,
                collection=collection,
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
        result = f"{context}\n\n{references}"

        # 6. Store in cache for future similar queries
        if cache_cfg.enabled:
            if query_embedding is None:
                query_embedding = self._embedder.embed_query(query)
            try:
                self._store.store_cached_response(
                    query_embedding=query_embedding,
                    query_text=query,
                    response=result,
                    model_id=self._embedder._model_name if hasattr(self._embedder, '_model_name') else "",
                    max_entries=cache_cfg.max_entries,
                )
                log.info(f"Cache STORE for query: '{query[:60]}'")
            except Exception as e:
                log.warning(f"Failed to cache response: {e}")

        return result


def create_rag_search_tool(
    config: AirRAGConfig,
    store: KnowledgeStore,
    embedder: Embedder,
    pipeline: RAGSearchPipeline | None = None,
) -> ToolDef:
    """Create the rag_search tool for the agent."""
    if pipeline is None:
        pipeline = RAGSearchPipeline(config, store, embedder)

    async def handler(
        query: str, top_k: int = 5, collection: str | None = None, **kwargs,
    ) -> str:
        # Semantic expansion runs in async layer (safe for shared httpx client)
        sem_variants = await pipeline.expand_semantic(query)
        return await asyncio.to_thread(
            pipeline.search, query, top_k, collection, sem_variants,
        )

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
                "collection": {
                    "type": "string",
                    "description": "Optional document collection to search within.",
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )
