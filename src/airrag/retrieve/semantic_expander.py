"""Semantic query expansion via LLM rewriting.

Uses the configured LLM backend to generate alternative phrasings of the
search query. Combined with keyword expansion, this significantly improves
recall for paraphrased and indirect questions.

The LLM backend is determined by whatever provider is configured in LLMClient
(OpenAI, Anthropic, Ollama, or local GGUF). No separate config needed.
"""

from __future__ import annotations

import asyncio
import logging
import re

from airrag.llm.client import LLMClient
from airrag.types import Message, Role

log = logging.getLogger(__name__)

_REWRITE_PROMPT = """Rewrite this search query in {n} different ways to find the same information.
Each rewrite should use different words but seek the same answer.
Return ONLY the rewritten queries, one per line. Do not number them. Do not explain.

Query: {query}"""


class SemanticQueryExpander:
    """LLM-based query expansion that generates alternative phrasings."""

    def __init__(self, llm: LLMClient, num_rewrites: int = 2):
        self._llm = llm
        self._num_rewrites = num_rewrites

    async def expand(self, query: str) -> list[str]:
        """Generate semantic rewrites of the query.

        Returns [original_query, rewrite1, rewrite2, ...].
        The original query is always included first as a safety net.
        """
        if not self._llm or self._num_rewrites <= 0:
            return [query]

        try:
            prompt = _REWRITE_PROMPT.format(n=self._num_rewrites, query=query)
            response = await self._llm.chat(
                [Message(role=Role.USER, content=prompt)],
                temperature=0.3,
                max_tokens=200,
            )

            rewrites = self._parse_rewrites(response.content, query)
            all_variants = [query] + rewrites[:self._num_rewrites]
            log.info(
                f"Semantic expansion: '{query[:60]}' -> {len(all_variants)} variants"
            )
            return all_variants

        except Exception as e:
            log.warning(f"Semantic query expansion failed ({e}), using original query only")
            return [query]

    @staticmethod
    def _parse_rewrites(text: str, original: str) -> list[str]:
        """Parse LLM output into clean rewrite strings."""
        lines = text.strip().split("\n")
        rewrites = []
        original_lower = original.lower().strip()

        for line in lines:
            # Clean up numbering, bullets, dashes
            cleaned = re.sub(r"^[\d.)\-*•]+\s*", "", line.strip())
            cleaned = cleaned.strip('" ')

            if not cleaned or len(cleaned) < 5:
                continue
            # Skip if it's just the original query repeated
            if cleaned.lower().strip() == original_lower:
                continue
            rewrites.append(cleaned)

        return rewrites
