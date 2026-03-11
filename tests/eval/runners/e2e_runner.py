"""End-to-end evaluation runner.

Runs the full RAG pipeline (retrieval + generation) and evaluates
both retrieval quality and generation quality in a single pass.

This runner is the most expensive (requires LLM inference) but gives
the most complete picture of system quality.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from tests.eval.dataset import EvalDataset, EvalQuestion
from tests.eval.metrics.generation import compute_all_generation_metrics
from tests.eval.metrics.retrieval import compute_all_retrieval_metrics

log = logging.getLogger(__name__)


@dataclass(slots=True)
class E2EQueryResult:
    """Result of evaluating a single query end-to-end."""

    question_id: str
    question: str
    category: str
    generated_answer: str
    retrieved_ids: list[int]
    retrieval_metrics: dict[str, float]
    generation_metrics: dict[str, float]
    latency_ms: float


@dataclass(slots=True)
class E2ERunResult:
    """Result of a complete end-to-end evaluation run."""

    per_query: list[E2EQueryResult] = field(default_factory=list)
    aggregate_retrieval: dict[str, float] = field(default_factory=dict)
    aggregate_generation: dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0


class E2ERunner:
    """End-to-end evaluation runner.

    Args:
        search_pipeline: RAGSearchPipeline instance (handles retrieval + formatting).
        llm_generate: Callable that takes (query, context) and returns answer string.
        embedder: Optional embedder for semantic similarity metrics.
        k_values: List of k values for retrieval metrics.
    """

    def __init__(
        self,
        search_pipeline: Any,  # RAGSearchPipeline
        llm_generate: Any,     # Callable[[str, str], str]
        embedder: Any = None,
        k_values: list[int] | None = None,
    ):
        self._pipeline = search_pipeline
        self._llm_generate = llm_generate
        self._embedder = embedder
        self._k_values = k_values or [1, 3, 5]

    def run(
        self,
        dataset: EvalDataset,
        answerable_only: bool = True,
    ) -> E2ERunResult:
        """Run end-to-end evaluation.

        Args:
            dataset: Loaded evaluation dataset.
            answerable_only: Skip unanswerable questions (default True).

        Returns:
            E2ERunResult with per-query and aggregate metrics.
        """
        questions = dataset.answerable if answerable_only else dataset.questions

        log.info(f"Starting E2E eval: {len(questions)} questions")
        result = E2ERunResult()
        start = time.perf_counter()

        for i, question in enumerate(questions):
            qr = self._eval_single(question)
            result.per_query.append(qr)

            if (i + 1) % 5 == 0:
                log.info(f"  E2E: {i+1}/{len(questions)} evaluated...")

        result.total_latency_ms = (time.perf_counter() - start) * 1000

        # Aggregate
        if result.per_query:
            ret_metrics = [qr.retrieval_metrics for qr in result.per_query]
            gen_metrics = [qr.generation_metrics for qr in result.per_query]

            for key in ret_metrics[0]:
                vals = [m[key] for m in ret_metrics if key in m]
                result.aggregate_retrieval[f"mean_{key}"] = sum(vals) / len(vals) if vals else 0.0

            # For generation, only aggregate numeric values
            for key in gen_metrics[0]:
                vals = [m[key] for m in gen_metrics if key in m and isinstance(m[key], (int, float))]
                if vals:
                    result.aggregate_generation[f"mean_{key}"] = sum(vals) / len(vals)

        log.info(f"E2E eval complete in {result.total_latency_ms:.0f}ms")
        return result

    def _eval_single(self, question: EvalQuestion) -> E2EQueryResult:
        """Evaluate a single question end-to-end."""
        start = time.perf_counter()

        # Run retrieval
        context = self._pipeline.search(question.question)

        # Generate answer
        answer = self._llm_generate(question.question, context)

        latency_ms = (time.perf_counter() - start) * 1000

        # Retrieval metrics (we don't have retrieved IDs from the pipeline
        # in this mode — pipeline returns formatted text, not IDs)
        retrieval_metrics: dict[str, float] = {"latency_ms": latency_ms}

        # Generation metrics
        gen_embedding = None
        ref_embedding = None
        if self._embedder and question.reference_answer:
            try:
                gen_embedding = self._embedder.embed_query(answer)
                ref_embedding = self._embedder.embed_query(question.reference_answer)
            except Exception:
                pass

        generation_metrics = compute_all_generation_metrics(
            generated=answer,
            reference=question.reference_answer,
            expected_keywords=list(question.expected_keywords) if question.expected_keywords else None,
            generated_embedding=gen_embedding,
            reference_embedding=ref_embedding,
        )

        return E2EQueryResult(
            question_id=question.id,
            question=question.question,
            category=question.category,
            generated_answer=answer,
            retrieved_ids=[],  # Not available in pipeline mode
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            latency_ms=latency_ms,
        )
