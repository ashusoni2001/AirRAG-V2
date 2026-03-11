"""Reranker quality metrics.

Measures the lift provided by the reranker over base retrieval.
Backend-aware: CrossEncoder scores are unbounded, FlashRank is [0,1].

Key insight: We compare retrieval metrics BEFORE and AFTER reranking
to measure actual value-add. If reranker doesn't improve metrics,
it's adding latency for nothing.
"""

from __future__ import annotations

from typing import Any

from tests.eval.metrics.retrieval import (
    compute_all_retrieval_metrics,
    reciprocal_rank,
)


def reranker_lift(
    pre_rerank_ids: list[int],
    post_rerank_ids: list[int],
    relevant_ids: set[int],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """Compute improvement from reranking for a single query.

    For each metric at each k, computes:
        lift = post_rerank_metric - pre_rerank_metric

    Positive lift = reranker helped. Negative = reranker hurt.

    Args:
        pre_rerank_ids: Ordered chunk IDs from retriever (before reranking).
        post_rerank_ids: Ordered chunk IDs after reranking.
        relevant_ids: Ground truth relevant chunk IDs.
        k_values: List of k values. Default [1, 3, 5].

    Returns:
        Dict with "lift_<metric>" keys. Positive = improvement.
    """
    if k_values is None:
        k_values = [1, 3, 5]

    pre = compute_all_retrieval_metrics(pre_rerank_ids, relevant_ids, k_values)
    post = compute_all_retrieval_metrics(post_rerank_ids, relevant_ids, k_values)

    lift: dict[str, float] = {}
    for key in pre:
        lift[f"lift_{key}"] = post[key] - pre[key]

    return lift


def aggregate_reranker_lift(
    all_lifts: list[dict[str, float]],
) -> dict[str, float]:
    """Aggregate reranker lift across multiple queries.

    Returns mean lift for each metric, plus summary stats.
    """
    if not all_lifts:
        return {}

    all_keys = all_lifts[0].keys()
    result: dict[str, float] = {}

    for key in all_keys:
        values = [d[key] for d in all_lifts if key in d]
        if values:
            result[f"mean_{key}"] = sum(values) / len(values)
            result[f"positive_rate_{key}"] = sum(1 for v in values if v > 0) / len(values)

    return result


def score_distribution(
    scores: list[float],
    backend: str = "cross-encoder",
) -> dict[str, float]:
    """Analyze reranker score distribution (backend-aware).

    CrossEncoder: unbounded scores (can be negative)
    FlashRank: scores in [0, 1]
    NoOp: scores unchanged from retrieval

    This helps detect:
    - Score compression (all scores clustered, poor discrimination)
    - Score inversion (relevant docs scored lower)

    Args:
        scores: Reranker scores in retrieval order.
        backend: "cross-encoder" | "flashrank" | "noop"

    Returns:
        Dict with distribution stats and backend-appropriate warnings.
    """
    if not scores:
        return {"count": 0, "mean": 0.0, "spread": 0.0, "discrimination": 0.0}

    n = len(scores)
    mean = sum(scores) / n
    max_s = max(scores)
    min_s = min(scores)
    spread = max_s - min_s

    # Discrimination: ratio of score spread to mean — higher = more discriminating
    discrimination = spread / abs(mean) if mean != 0 else spread

    result = {
        "count": float(n),
        "mean": mean,
        "max": max_s,
        "min": min_s,
        "spread": spread,
        "discrimination": discrimination,
        "backend": 0.0,  # Placeholder for backend type encoding
    }

    # Backend-specific checks
    if backend == "cross-encoder":
        # CrossEncoder scores can be negative; good discrimination > 2.0 spread
        result["score_range_ok"] = 1.0  # Unbounded is always OK
    elif backend == "flashrank":
        # FlashRank should be [0,1]; warn if outside
        result["score_range_ok"] = 1.0 if (min_s >= -0.01 and max_s <= 1.01) else 0.0
    else:
        result["score_range_ok"] = 1.0

    return result
