"""BGE-M3 full-capacity RAG search tool.

Three-stage pipeline: Dense+Sparse → ColBERT → CrossEncoder → Citations.
This is a SEPARATE flow from the existing rag_search.py.
The existing rag_search.py is NOT modified.
"""

from __future__ import annotations

import asyncio
import logging

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ToolDef
from airrag.index.bgem3_embedder import BGEM3Embedder
from airrag.retrieve.bgem3_retriever import BGEM3Retriever
from airrag.retrieve.citations import CitationSet
from airrag.retrieve.query_expander import KeywordQueryExpander
from airrag.retrieve.reranker import create_reranker
from airrag.store.bgem3_store import BGEM3Store
from airrag.types import RetrievedChunk

log = logging.getLogger(__name__)


class BGEM3RAGSearchPipeline:
    """Full RAG pipeline using BGE-M3 three-stage retrieval.

    Stage 1: Dense + Sparse + RRF → stage1_top_k candidates
    Stage 2: ColBERT MaxSim rerank → colbert_top_k candidates
    Stage 3: CrossEncoder rerank → final_top_k results
    """

    def __init__(
        self,
        config: AirRAGConfig,
        store: BGEM3Store,
        embedder: BGEM3Embedder,
        retrieval_mode: str = "dense+sparse",
        stage1_top_k: int = 100,
        colbert_rerank: bool = True,
        colbert_top_k: int = 20,
        crossencoder_rerank: bool = True,
    ):
        self._config = config
        self._store = store
        self._embedder = embedder
        self._retrieval_mode = retrieval_mode
        self._stage1_top_k = stage1_top_k
        self._colbert_rerank = colbert_rerank
        self._colbert_top_k = colbert_top_k
        self._crossencoder_rerank = crossencoder_rerank

        self._retriever = BGEM3Retriever(
            store=store,
            embedder=embedder,
            retrieval_mode=retrieval_mode,
            rrf_k=config.retriever.rrf_k,
        )

        # Query expansion (same as base pipeline)
        self._expander = (
            KeywordQueryExpander() if config.query_expansion.enabled else None
        )

        # Reuse existing CrossEncoder reranker (shared component, not modified)
        self._reranker = (
            create_reranker(config.reranker) if crossencoder_rerank else None
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        collection: str | None = None,
    ) -> str:
        """Run the full three-stage RAG pipeline.

        Returns formatted results with citations.
        """
        log.info(
            f"BGEM3 RAG search: query='{query[:80]}', top_k={top_k}, "
            f"collection={collection}, mode={self._retrieval_mode}"
        )

        # Query expansion (keyword variants)
        variants = [query]
        if self._expander:
            variants = self._expander.expand(query)
            log.debug(f"Keyword expansion: {len(variants)} variants")

        # Multi-query retrieval: encode each variant, retrieve, deduplicate
        all_results = []
        colbert_top_k = self._colbert_top_k if self._colbert_rerank else None

        for variant in variants:
            query_output = self._embedder.encode_query(variant)
            variant_results = self._retriever.retrieve(
                query_output=query_output,
                stage1_top_k=self._stage1_top_k,
                colbert_top_k=colbert_top_k,
                collection=collection,
            )
            all_results.extend(variant_results)

        # Deduplicate by chunk ID, keep best score
        seen: dict[int, "RetrievedChunk"] = {}
        for rc in all_results:
            if rc.chunk.id not in seen or rc.score > seen[rc.chunk.id].score:
                seen[rc.chunk.id] = rc
        results = sorted(seen.values(), key=lambda x: x.score, reverse=True)

        log.info(
            f"After Stage 1+2 ({len(variants)} variants): "
            f"{len(results)} unique candidates"
        )

        if not results:
            log.warning(f"BGEM3 RAG search found nothing for: '{query[:80]}'")
            return "No relevant information found in the knowledge base."

        # Stage 3: CrossEncoder reranking (optional)
        if self._reranker is not None:
            crossencoder_top_k = self._config.bgem3.stages.crossencoder_top_k
            results = self._reranker.rerank(
                query, results, top_k=crossencoder_top_k,
            )
            log.info(f"After Stage 3 (CrossEncoder): {len(results)} results")

        # Filter by minimum relevance score
        min_score = getattr(self._config.retriever, "min_relevance_score", 0.1)
        results = [rc for rc in results if rc.score >= min_score]

        # Apply final top_k
        results = results[:top_k]

        log.info(f"Final output: {len(results)} chunks (min_score={min_score})")

        if not results:
            return "No relevant information found in the knowledge base."

        # Format with citations (reuses existing CitationSet)
        citations = CitationSet()
        context = citations.format_context_with_citations(results)
        references = citations.format_references()
        return f"{context}\n\n{references}"


def create_bgem3_analyze_tool(
    config: AirRAGConfig,
    pipeline: BGEM3RAGSearchPipeline,
) -> ToolDef:
    """Create the analyze_data tool backed by the BGEM3 pipeline.

    Same tool interface as the base analyze tool — uses BGEM3 pipeline.search()
    instead of base RAGSearchPipeline.search().
    """

    async def handler(
        query: str,
        output_format: str = "table",
        collection: str | None = None,
        **kwargs,
    ) -> str:
        results = await asyncio.to_thread(pipeline.search, query, 10, collection)

        if "No relevant information" in results:
            return results

        format_instructions = {
            "table": (
                "Present the data in a well-formatted markdown table. "
                "Include headers and align columns. Use exact values from the data."
            ),
            "summary": (
                "Provide a concise summary of the key findings. "
                "Use bullet points for clarity. Include specific numbers and facts."
            ),
            "comparison": (
                "Compare the items side-by-side in a markdown table. "
                "Highlight key differences and similarities."
            ),
            "statistics": (
                "Extract and present numerical data, counts, ranges, and averages. "
                "Use a markdown table for the statistics."
            ),
        }

        instruction = format_instructions.get(output_format, format_instructions["table"])

        return (
            f"## Retrieved Data for Analysis\n\n{results}\n\n"
            f"## Analysis Request\n"
            f"Query: {query}\n"
            f"Requested format: {output_format}\n\n"
            f"**Instructions:** {instruction}"
        )

    return ToolDef(
        name="analyze_data",
        description=(
            "Analyze structured data from indexed documents. Can compare items, "
            "aggregate data, filter information, and generate summaries. "
            "Use this when the user asks to compare, analyze, summarize, "
            "or generate tables from the data."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to analyze — be specific about what data to look for.",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["table", "summary", "comparison", "statistics"],
                    "description": "How to format the output (default: table)",
                    "default": "table",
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


def create_bgem3_rag_search_tool(
    config: AirRAGConfig,
    store: BGEM3Store,
    embedder: BGEM3Embedder,
    pipeline: BGEM3RAGSearchPipeline | None = None,
    **pipeline_kwargs,
) -> ToolDef:
    """Create the rag_search tool backed by the BGEM3 pipeline.

    Same tool name ('rag_search') — only one pipeline is active at a time.
    The agent doesn't need to know which pipeline is behind the tool.
    """
    if pipeline is None:
        pipeline = BGEM3RAGSearchPipeline(
            config, store, embedder, **pipeline_kwargs,
        )

    async def handler(
        query: str, top_k: int = 5, collection: str | None = None, **kwargs,
    ) -> str:
        return await asyncio.to_thread(
            pipeline.search, query, top_k, collection,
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
