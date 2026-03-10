"""LLM-powered query rewriting for improved retrieval.

Generates multiple search variants from a user query to capture
different phrasings, synonyms, and perspectives.
"""

from __future__ import annotations

import json
import logging
from typing import Any

log = logging.getLogger(__name__)

_REWRITE_PROMPT = """Generate {num_variants} alternative search queries for the given question.
Each variant should capture a different aspect or phrasing to improve document retrieval.
Include the original query as variant 1.

Rules:
- Keep queries concise (under 20 words each)
- Use different keywords and phrasings
- Include both specific and broader formulations
- Output ONLY a JSON array of strings, no other text

Question: {query}"""


class LLMQueryRewriter:
    """Uses LLM to generate query variants for multi-query retrieval."""

    def __init__(self, llm_client: Any, num_variants: int = 3):
        self._llm = llm_client
        self._num_variants = num_variants

    async def rewrite(self, query: str) -> list[str]:
        """Generate query variants using LLM."""
        try:
            prompt = _REWRITE_PROMPT.format(
                query=query, num_variants=self._num_variants
            )
            response = await self._llm.generate(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.7,
            )
            # Parse JSON array from response
            text = response.content.strip()
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()

            variants = json.loads(text)
            if isinstance(variants, list) and all(isinstance(v, str) for v in variants):
                # Ensure original query is included
                if query not in variants:
                    variants.insert(0, query)
                return variants[:self._num_variants + 1]
        except Exception as e:
            log.warning(f"Query rewriting failed: {e}")

        return [query]


class HybridQueryExpander:
    """Combines keyword expansion (free) with optional LLM rewriting."""

    def __init__(
        self,
        keyword_expander=None,
        llm_rewriter: LLMQueryRewriter | None = None,
    ):
        self._keyword = keyword_expander
        self._llm = llm_rewriter

    async def expand(self, query: str) -> list[str]:
        """Expand query using available methods."""
        variants = [query]

        # Keyword expansion (free, always available)
        if self._keyword:
            kw_variants = self._keyword.expand(query)
            for v in kw_variants:
                if v not in variants:
                    variants.append(v)

        # LLM rewriting (costs tokens, higher quality)
        if self._llm:
            llm_variants = await self._llm.rewrite(query)
            for v in llm_variants:
                if v not in variants:
                    variants.append(v)

        return variants
