"""Quality gate — pytest regression tests for RAG pipeline quality.

These tests run against the live pipeline with indexed data.
They enforce minimum quality thresholds that must be maintained
across code changes.

Usage:
    pytest tests/eval/test_quality_gate.py -v --tb=short

Requirements:
    - Indexed documents in LanceDB (at least one document)
    - Eval dataset at tests/eval/datasets/questions.json
    - GPU/CPU for embedder

These are SLOW tests (they load models). Mark with @pytest.mark.slow
and exclude from CI fast-path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Quality targets — these represent where we WANT the pipeline to be.
#
# Baseline (2026-03-11, with reranker): MRR=0.678, Recall@5=0.447, Hit@5=0.789
# MRR passes. Recall@5 and Hit@5 do NOT pass — these are real pipeline gaps
# that need investigation (ground truth accuracy + retrieval improvements).
#
# Do NOT lower these to make tests pass. Fix the pipeline instead.
THRESHOLDS = {
    "mean_rr": 0.5,
    "mean_recall@5": 0.6,
    "mean_hit@5": 0.85,
}


# Skip all tests if eval dataset doesn't exist
DATASET_PATH = Path(__file__).parent / "datasets" / "questions.json"
SKIP_REASON = f"Eval dataset not found: {DATASET_PATH}"


@pytest.fixture(scope="module")
def eval_dataset():
    """Load evaluation dataset."""
    if not DATASET_PATH.exists():
        pytest.skip(SKIP_REASON)

    from tests.eval.dataset import load_dataset, validate_dataset_completeness

    dataset = load_dataset(DATASET_PATH)

    if not dataset.answerable:
        pytest.skip("Eval dataset has no answerable questions (stub dataset)")

    warnings = validate_dataset_completeness(dataset)
    if warnings:
        for w in warnings:
            print(f"  Dataset warning: {w}")

    return dataset


@pytest.fixture(scope="module")
def pipeline_components():
    """Initialize pipeline components for evaluation.

    This is expensive (loads models), so scope="module" keeps
    them alive for all tests in this file.
    """
    if not DATASET_PATH.exists():
        pytest.skip(SKIP_REASON)

    from airrag.config import AirRAGConfig
    from airrag.index.embedder import create_embedder
    from airrag.retrieve.reranker import create_reranker
    from airrag.retrieve.retriever import HybridRetriever
    from airrag.store.knowledge_store import KnowledgeStore

    config = AirRAGConfig.default()
    store = KnowledgeStore(config.storage.knowledge_db)
    store.connect()
    embedder = create_embedder(
        model_name=config.embedder.model_name,
        device=config.embedder.device,
    )
    retriever = HybridRetriever(store, config.retriever)
    reranker = create_reranker(config.reranker)

    return {
        "config": config,
        "store": store,
        "embedder": embedder,
        "retriever": retriever,
        "reranker": reranker,
    }


@pytest.fixture(scope="module")
def eval_result(eval_dataset, pipeline_components):
    """Run the evaluation and cache results for all tests."""
    from tests.eval.runners.retrieval_runner import RetrievalRunner

    runner = RetrievalRunner(
        retriever=pipeline_components["retriever"],
        embedder=pipeline_components["embedder"],
        reranker=pipeline_components["reranker"],
        k_values=[1, 3, 5, 10],
        rerank_top_k=pipeline_components["config"].retriever.rerank_top_k,
    )

    return runner.run(eval_dataset, answerable_only=True)


@pytest.mark.slow
class TestRetrievalQualityGate:
    """Regression tests for retrieval quality."""

    def test_mrr_above_threshold(self, eval_result):
        mrr = eval_result.aggregate.get("mean_rr", 0)
        threshold = THRESHOLDS["mean_rr"]
        assert mrr >= threshold, (
            f"MRR {mrr:.4f} below threshold {threshold}. "
            f"Retrieval quality has regressed."
        )

    def test_recall_at_5_above_threshold(self, eval_result):
        recall = eval_result.aggregate.get("mean_recall@5", 0)
        threshold = THRESHOLDS["mean_recall@5"]
        assert recall >= threshold, (
            f"Recall@5 {recall:.4f} below threshold {threshold}. "
            f"Retrieval coverage has regressed."
        )

    def test_hit_rate_at_5_above_threshold(self, eval_result):
        hit = eval_result.aggregate.get("mean_hit@5", 0)
        threshold = THRESHOLDS["mean_hit@5"]
        assert hit >= threshold, (
            f"Hit@5 {hit:.4f} below threshold {threshold}. "
            f"Too many queries returning zero relevant results."
        )

    def test_no_category_below_minimum(self, eval_result):
        """Every category (with >= 3 answerable questions) must achieve
        at least 50% of the aggregate MRR.

        Categories with fewer than 3 questions are excluded — too few
        samples for a meaningful threshold. Adversarial questions are
        also excluded as they are intentionally designed to be hard.
        """
        aggregate_mrr = eval_result.aggregate.get("mean_rr", 0)
        min_category_mrr = aggregate_mrr * 0.5

        # Count answerable per category
        cat_counts: dict[str, int] = {}
        for qr in eval_result.per_query:
            if qr.is_answerable:
                cat_counts[qr.category] = cat_counts.get(qr.category, 0) + 1

        skip_cats = {"adversarial"}  # intentionally hard, not a regression signal
        failures = []
        for cat, metrics in eval_result.per_category.items():
            if cat in skip_cats or cat_counts.get(cat, 0) < 3:
                continue
            cat_mrr = metrics.get("mean_rr", 0)
            if cat_mrr < min_category_mrr:
                failures.append(
                    f"Category '{cat}' MRR {cat_mrr:.4f} below "
                    f"minimum {min_category_mrr:.4f} (50% of aggregate, n={cat_counts[cat]})"
                )

        assert not failures, "\n".join(failures)

    def test_hard_questions_not_zero(self, eval_result):
        """Hard questions should have non-zero retrieval success."""
        if "hard" in eval_result.per_difficulty:
            hard_hit = eval_result.per_difficulty["hard"].get("mean_hit@5", 0)
            assert hard_hit > 0, (
                "All hard questions have zero Hit@5 — "
                "either questions are too hard or retrieval is broken"
            )
