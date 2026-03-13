"""Analyze data tool: structured data analysis with collection-aware retrieval.

V2 rewrite: Supports output format selection, collection filtering,
and returns structured analysis context for the LLM.
"""

from __future__ import annotations

import asyncio
import logging

from airrag.config import AirRAGConfig
from airrag.conversation.engine import ToolDef
from airrag.index.embedder import Embedder
from airrag.store.knowledge_store import KnowledgeStore
from airrag.tools.rag_search import RAGSearchPipeline

log = logging.getLogger(__name__)


def create_analyze_tool(
    config: AirRAGConfig,
    store: KnowledgeStore,
    embedder: Embedder,
    pipeline: RAGSearchPipeline | None = None,
) -> ToolDef:
    """Create the analyze_data tool for the agent."""
    if pipeline is None:
        pipeline = RAGSearchPipeline(config, store, embedder)

    async def handler(
        query: str,
        output_format: str = "table",
        collection: str | None = None,
        **kwargs,
    ) -> str:
        # Semantic expansion in async layer (safe for shared httpx client)
        sem_variants = await pipeline.expand_semantic(query)
        # Retrieve relevant data (more chunks for analysis)
        results = await asyncio.to_thread(pipeline.search, query, 10, collection, sem_variants)

        if "No relevant information" in results:
            return results

        # Build format-specific instructions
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
                "Highlight key differences and similarities. "
                "Include a brief verdict or recommendation if applicable."
            ),
            "statistics": (
                "Extract and present numerical data, counts, ranges, and averages. "
                "Use a markdown table for the statistics. Note any patterns or outliers."
            ),
        }

        instruction = format_instructions.get(
            output_format,
            format_instructions["table"],
        )

        analysis_context = (
            f"## Retrieved Data for Analysis\n\n{results}\n\n"
            f"## Analysis Request\n"
            f"Query: {query}\n"
            f"Requested format: {output_format}\n\n"
            f"**Instructions:** {instruction}"
        )
        return analysis_context

    return ToolDef(
        name="analyze_data",
        description=(
            "Analyze structured data from indexed documents. Can compare items, "
            "aggregate data, filter information, and generate summaries. "
            "Outputs markdown tables, comparisons, or statistics. "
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
