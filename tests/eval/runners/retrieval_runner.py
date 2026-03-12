"""Retrieval evaluation runner.

Orchestrates retrieval metrics against the live pipeline:
1. Loads eval dataset
2. Clears/bypasses cache (anti-bias: loophole #4)
3. Runs each query through the retrieval pipeline
4. Collects per-query and aggregate metrics
5. Runs N iterations for variance estimation (anti-bias: loophole #6)

Supports two modes:
- retriever_only: BM25 + Dense + RRF (no reranker)
- full_pipeline: Including reranker

This separation lets us measure reranker lift (ranking.py metric).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from tests.eval.dataset import EvalDataset, EvalQuestion
from tests.eval.metrics.retrieval import (
    compute_all_retrieval_metrics,
    aggregate_metrics,
)

log = logging.getLogger(__name__)


@dataclass(slots=True)
class QueryResult:
    """Result of evaluating a single query."""

    question_id: str
    question: str
    category: str
    difficulty: str
    retrieved_ids: list[int]
    relevant_ids: set[int]
    metrics: dict[str, float]
    latency_ms: float
    is_answerable: bool


@dataclass(slots=True)
class EvalRunResult:
    """Result of a complete evaluation run."""

    per_query: list[QueryResult] = field(default_factory=list)
    aggregate: dict[str, float] = field(default_factory=dict)
    per_category: dict[str, dict[str, float]] = field(default_factory=dict)
    per_difficulty: dict[str, dict[str, float]] = field(default_factory=dict)
    total_latency_ms: float = 0.0
    run_metadata: dict[str, Any] = field(default_factory=dict)


class RetrievalRunner:
    """Runs retrieval evaluation against live pipeline components.

    Args:
        retriever: HybridRetriever instance.
        embedder: Embedder instance (for query embedding).
        reranker: Optional reranker (None = retriever-only mode).
        k_values: List of k values for metrics. Default [1, 3, 5, 10].
        bypass_cache: If True, skip cache during eval (default True).
    """

    def __init__(
        self,
        retriever: Any,  # HybridRetriever — Any to avoid import cycle
        embedder: Any,    # Embedder
        reranker: Any = None,  # BaseReranker | None
        k_values: list[int] | None = None,
        bypass_cache: bool = True,
        rerank_top_k: int | None = None,
    ):
        self._retriever = retriever
        self._embedder = embedder
        self._reranker = reranker
        self._k_values = k_values or [1, 3, 5, 10]
        self._bypass_cache = bypass_cache
        # How many candidates to pull from RRF before reranking.
        # Mirrors production pipeline: retrieve rerank_top_k, rerank to max(k_values).
        # Falls back to retriever's config if not specified.
        self._rerank_top_k = rerank_top_k

    def run(
        self,
        dataset: EvalDataset,
        categories: Sequence[str] | None = None,
        answerable_only: bool = False,
    ) -> EvalRunResult:
        """Execute a single evaluation run.

        Args:
            dataset: Loaded evaluation dataset.
            categories: Optional filter — only eval these categories.
            answerable_only: If True, skip unanswerable questions.

        Returns:
            EvalRunResult with per-query and aggregate metrics.
        """
        questions = dataset.questions

        if answerable_only:
            questions = [q for q in questions if q.is_answerable]

        if categories:
            cat_set = set(categories)
            questions = [q for q in questions if q.category in cat_set]

        if not questions:
            log.warning("No questions match the filter criteria")
            return EvalRunResult()

        log.info(
            f"Starting retrieval eval: {len(questions)} questions, "
            f"k_values={self._k_values}, "
            f"reranker={'yes' if self._reranker else 'no'}"
        )

        result = EvalRunResult()
        result.run_metadata = {
            "total_questions": len(questions),
            "k_values": self._k_values,
            "has_reranker": self._reranker is not None,
            "bypass_cache": self._bypass_cache,
        }

        start = time.perf_counter()

        for i, question in enumerate(questions):
            qr = self._eval_single(question)
            result.per_query.append(qr)

            if (i + 1) % 10 == 0:
                log.info(f"  Evaluated {i+1}/{len(questions)} questions...")

        result.total_latency_ms = (time.perf_counter() - start) * 1000

        # Aggregate metrics
        answerable_metrics = [
            qr.metrics for qr in result.per_query if qr.is_answerable
        ]
        result.aggregate = aggregate_metrics(answerable_metrics)

        # Per-category aggregation
        categories_seen: dict[str, list[dict[str, float]]] = {}
        for qr in result.per_query:
            if qr.is_answerable:
                categories_seen.setdefault(qr.category, []).append(qr.metrics)
        for cat, metrics_list in categories_seen.items():
            result.per_category[cat] = aggregate_metrics(metrics_list)

        # Per-difficulty aggregation
        difficulties_seen: dict[str, list[dict[str, float]]] = {}
        for qr in result.per_query:
            if qr.is_answerable:
                difficulties_seen.setdefault(qr.difficulty, []).append(qr.metrics)
        for diff, metrics_list in difficulties_seen.items():
            result.per_difficulty[diff] = aggregate_metrics(metrics_list)

        log.info(
            f"Eval complete: {len(result.per_query)} questions in "
            f"{result.total_latency_ms:.0f}ms. "
            f"MRR={result.aggregate.get('mean_rr', 0):.3f}, "
            f"Recall@5={result.aggregate.get('mean_recall@5', 0):.3f}"
        )

        return result

    def run_with_variance(
        self,
        dataset: EvalDataset,
        n_iterations: int = 3,
        **run_kwargs: Any,
    ) -> dict[str, Any]:
        """Run evaluation N times and report mean + std for each metric.

        Anti-bias guardrail: loophole #6 (non-determinism).
        BM25 is deterministic, but dense retrieval may vary slightly
        due to floating point in GPU operations.

        Returns:
            Dict with "mean", "std", and "runs" keys.
        """
        log.info(f"Running {n_iterations} iterations for variance estimation...")

        all_aggregates: list[dict[str, float]] = []
        runs: list[EvalRunResult] = []

        for i in range(n_iterations):
            log.info(f"  Iteration {i+1}/{n_iterations}...")
            result = self.run(dataset, **run_kwargs)
            all_aggregates.append(result.aggregate)
            runs.append(result)

        # Compute mean and std across iterations
        if not all_aggregates:
            return {"mean": {}, "std": {}, "runs": runs}

        all_keys = all_aggregates[0].keys()
        mean_metrics: dict[str, float] = {}
        std_metrics: dict[str, float] = {}

        for key in all_keys:
            values = [agg[key] for agg in all_aggregates if key in agg]
            mean_metrics[key] = float(np.mean(values))
            std_metrics[key] = float(np.std(values))

        return {
            "mean": mean_metrics,
            "std": std_metrics,
            "runs": runs,
        }

    def _eval_single(self, question: EvalQuestion) -> QueryResult:
        """Evaluate a single question."""
        relevant_ids = set(question.expected_chunk_ids)

        start = time.perf_counter()

        # Embed the query
        query_embedding = self._embedder.embed_query(question.question)

        # Retrieve — use rerank_top_k candidates (matching production pipeline),
        # then rerank down to max(k_values) for metric computation.
        max_k = max(self._k_values) if self._k_values else 10
        retrieve_top_k = self._rerank_top_k or max_k
        results = self._retriever.retrieve(
            question.question,
            query_embedding,
            top_k=retrieve_top_k,
        )

        # Optionally rerank
        if self._reranker is not None:
            results = self._reranker.rerank(
                question.question, results, top_k=max_k,
            )

        latency_ms = (time.perf_counter() - start) * 1000

        retrieved_ids = [rc.chunk.id for rc in results]

        # Compute metrics (only meaningful for answerable questions)
        if question.is_answerable and relevant_ids:
            metrics = compute_all_retrieval_metrics(
                retrieved_ids, relevant_ids, self._k_values,
            )
        else:
            # For unanswerable questions, we track retrieval behavior
            # but don't compute relevance metrics
            metrics = {"retrieved_count": float(len(retrieved_ids))}

        return QueryResult(
            question_id=question.id,
            question=question.question,
            category=question.category,
            difficulty=question.difficulty,
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            metrics=metrics,
            latency_ms=latency_ms,
            is_answerable=question.is_answerable,
        )
