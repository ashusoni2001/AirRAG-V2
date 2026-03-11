"""Round-trip evaluation runner.

Auto-discovers retrieval failures without manually curated questions:
1. Sample chunks from the index
2. Generate a question from each chunk (using LLM or template)
3. Run the question through retrieval
4. Verify the source chunk appears in results

If the source chunk isn't retrieved, we've found a retrieval blind spot.

This is the "inventor insight" — broad coverage without manual effort.
Curated questions test known requirements; round-trip tests discover
unknown failures.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from tests.eval.metrics.retrieval import reciprocal_rank, hit_rate

log = logging.getLogger(__name__)


class LLMCallable(Protocol):
    """LLM call interface for question generation."""

    def __call__(self, prompt: str) -> str: ...


QUESTION_GEN_PROMPT = """Given the following text passage, generate a specific factual question that can ONLY be answered using information in this passage.

Passage:
{chunk_text}

Rules:
- The question must be answerable from the passage alone
- Use specific details, names, numbers, or technical terms from the passage
- Do not ask vague or overly general questions
- Respond with ONLY the question, nothing else

Question:"""


@dataclass(frozen=True, slots=True)
class RoundTripResult:
    """Result of a single round-trip test."""

    chunk_id: int
    source: str
    generated_question: str
    retrieved_ids: list[int]
    source_retrieved: bool
    source_rank: int  # -1 if not found
    rr: float
    hit_at_5: float


@dataclass(slots=True)
class RoundTripReport:
    """Aggregate report from round-trip testing."""

    results: list[RoundTripResult] = field(default_factory=list)
    total_tested: int = 0
    total_found: int = 0
    hit_rate_at_5: float = 0.0
    mean_rr: float = 0.0
    failures: list[RoundTripResult] = field(default_factory=list)
    elapsed_ms: float = 0.0


class RoundTripRunner:
    """Runs round-trip retrieval tests on sampled chunks.

    Args:
        retriever: HybridRetriever instance.
        embedder: Embedder instance.
        llm_call: Optional LLM for question generation. If None, uses
            template-based question generation (less realistic but
            no LLM dependency).
        sample_size: Number of chunks to test. Default 50.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        retriever: Any,
        embedder: Any,
        llm_call: LLMCallable | None = None,
        sample_size: int = 50,
        seed: int = 42,
    ):
        self._retriever = retriever
        self._embedder = embedder
        self._llm_call = llm_call
        self._sample_size = sample_size
        self._rng = random.Random(seed)

    def run(
        self,
        chunks: list[Any],  # list[Chunk]
        top_k: int = 10,
    ) -> RoundTripReport:
        """Execute round-trip tests on a sample of chunks.

        Args:
            chunks: All indexed chunks (from KnowledgeStore.get_all_chunks()).
            top_k: Number of results to retrieve per query.

        Returns:
            RoundTripReport with per-chunk results and aggregates.
        """
        # Sample chunks
        if len(chunks) > self._sample_size:
            sampled = self._rng.sample(chunks, self._sample_size)
        else:
            sampled = list(chunks)

        log.info(
            f"Round-trip test: {len(sampled)} chunks sampled from {len(chunks)} total"
        )

        start = time.perf_counter()
        report = RoundTripReport(total_tested=len(sampled))

        for i, chunk in enumerate(sampled):
            result = self._test_chunk(chunk, top_k)
            report.results.append(result)

            if result.source_retrieved:
                report.total_found += 1
            else:
                report.failures.append(result)

            if (i + 1) % 10 == 0:
                log.info(f"  Round-trip: {i+1}/{len(sampled)} tested...")

        report.elapsed_ms = (time.perf_counter() - start) * 1000

        if report.results:
            report.hit_rate_at_5 = sum(
                r.hit_at_5 for r in report.results
            ) / len(report.results)
            report.mean_rr = sum(r.rr for r in report.results) / len(report.results)

        log.info(
            f"Round-trip complete: {report.total_found}/{report.total_tested} found, "
            f"Hit@5={report.hit_rate_at_5:.2%}, MRR={report.mean_rr:.3f}, "
            f"{len(report.failures)} failures"
        )

        return report

    def _test_chunk(self, chunk: Any, top_k: int) -> RoundTripResult:
        """Test a single chunk: generate question → retrieve → check."""
        # Generate question
        question = self._generate_question(chunk.text)

        # Embed and retrieve
        query_embedding = self._embedder.embed_query(question)
        results = self._retriever.retrieve(question, query_embedding, top_k=top_k)
        retrieved_ids = [rc.chunk.id for rc in results]

        # Check if source chunk is in results
        relevant = {chunk.id}
        rr = reciprocal_rank(retrieved_ids, relevant)
        hit_5 = hit_rate(retrieved_ids, relevant, k=5)

        source_rank = -1
        for rank, rid in enumerate(retrieved_ids):
            if rid == chunk.id:
                source_rank = rank + 1  # 1-indexed
                break

        return RoundTripResult(
            chunk_id=chunk.id,
            source=chunk.source,
            generated_question=question,
            retrieved_ids=retrieved_ids,
            source_retrieved=chunk.id in set(retrieved_ids),
            source_rank=source_rank,
            rr=rr,
            hit_at_5=hit_5,
        )

    def _generate_question(self, chunk_text: str) -> str:
        """Generate a question from chunk text.

        Uses LLM if available, otherwise falls back to template-based
        generation (extract key terms and form a question).
        """
        if self._llm_call is not None:
            try:
                prompt = QUESTION_GEN_PROMPT.format(chunk_text=chunk_text[:1500])
                question = self._llm_call(prompt).strip()
                if question and len(question) > 10:
                    return question
            except Exception as e:
                log.warning(f"LLM question generation failed: {e}")

        # Fallback: template-based — use first meaningful sentence as query
        return self._template_question(chunk_text)

    @staticmethod
    def _template_question(text: str) -> str:
        """Generate a simple query from chunk text without LLM.

        Strategy: extract the first substantial sentence and rephrase
        as a "what is" question, or use it directly as a search query.
        For round-trip testing, exact phrasing doesn't matter much —
        we're testing if the embedding space can find the source chunk.
        """
        # Take first 200 chars, find first sentence
        snippet = text[:200].strip()
        # Split on sentence boundary
        parts = snippet.split(". ")
        if parts:
            first = parts[0].strip().rstrip(".")
            if len(first) > 20:
                return first
        # Fallback: first 100 chars
        return snippet[:100]
