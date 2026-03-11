"""Retrieval quality metrics.

Pure functions — no side effects, no state, no I/O.
Each metric is mathematically defined and unit-tested against hand-computed values.

Metrics implemented:
- MRR (Mean Reciprocal Rank)
- Recall@k
- Precision@k
- Hit Rate (Hit@k)
- NDCG@k (via sklearn for correctness guarantee)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import ndcg_score as _sklearn_ndcg


def reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """Reciprocal rank of the first relevant result.

    RR = 1/rank of first relevant document, or 0 if none found.

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Set of ground truth relevant chunk IDs.

    Returns:
        Float in [0, 1]. Higher is better.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def mrr(
    queries_retrieved: list[list[int]],
    queries_relevant: list[set[int]],
) -> float:
    """Mean Reciprocal Rank across multiple queries.

    MRR = (1/|Q|) * sum(1/rank_i) for each query i.

    Args:
        queries_retrieved: List of retrieved ID lists, one per query.
        queries_relevant: List of relevant ID sets, one per query.

    Returns:
        Float in [0, 1]. Higher is better.

    Raises:
        ValueError: If input lists have different lengths.
    """
    if len(queries_retrieved) != len(queries_relevant):
        raise ValueError(
            f"Mismatched lengths: {len(queries_retrieved)} retrieved vs "
            f"{len(queries_relevant)} relevant"
        )
    if not queries_retrieved:
        return 0.0

    rr_sum = sum(
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(queries_retrieved, queries_relevant)
    )
    return rr_sum / len(queries_retrieved)


def recall_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Recall@k — fraction of relevant documents found in top-k results.

    Recall@k = |relevant ∩ retrieved[:k]| / |relevant|

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Set of ground truth relevant chunk IDs.
        k: Number of top results to consider.

    Returns:
        Float in [0, 1]. Higher is better. Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(relevant_ids & top_k) / len(relevant_ids)


def precision_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Precision@k — fraction of top-k results that are relevant.

    Precision@k = |relevant ∩ retrieved[:k]| / k

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Set of ground truth relevant chunk IDs.
        k: Number of top results to consider.

    Returns:
        Float in [0, 1]. Higher is better. Returns 0.0 if k is 0.
    """
    if k == 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(relevant_ids & top_k) / k


def hit_rate(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Hit Rate (Hit@k) — whether ANY relevant document appears in top-k.

    Hit@k = 1.0 if |relevant ∩ retrieved[:k]| > 0, else 0.0

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Set of ground truth relevant chunk IDs.
        k: Number of top results to consider.

    Returns:
        0.0 or 1.0.
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return 1.0 if relevant_ids & top_k else 0.0


def ndcg_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """NDCG@k using sklearn for correctness guarantee.

    Normalized Discounted Cumulative Gain — measures ranking quality
    accounting for position. Uses binary relevance (1 if relevant, 0 otherwise).

    We delegate to sklearn.metrics.ndcg_score to avoid reimplementation bugs
    (anti-bias guardrail: use established library for non-trivial math).

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Set of ground truth relevant chunk IDs.
        k: Number of top results to consider.

    Returns:
        Float in [0, 1]. Higher is better. Returns 0.0 if no relevant docs exist.
    """
    if not relevant_ids or not retrieved_ids or k == 0:
        return 0.0

    top_k = retrieved_ids[:k]

    # sklearn requires at least 2 documents
    if len(top_k) < 2:
        # Single document: NDCG is 1.0 if relevant, 0.0 otherwise
        return 1.0 if top_k[0] in relevant_ids else 0.0

    # Build binary relevance vectors
    # y_true: ideal relevance (1 for each relevant doc position)
    # y_score: predicted relevance (1 if retrieved, decreasing by position)
    y_true = np.array([[1.0 if doc_id in relevant_ids else 0.0 for doc_id in top_k]])
    # Use inverse rank as score so sklearn respects our ordering
    y_score = np.array([[1.0 / (i + 1) for i in range(len(top_k))]])

    # sklearn ndcg_score handles the DCG/IDCG computation
    return float(_sklearn_ndcg(y_true, y_score, k=k))


def compute_all_retrieval_metrics(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """Compute all retrieval metrics for a single query at multiple k values.

    Args:
        retrieved_ids: Ordered list of chunk IDs returned by retrieval.
        relevant_ids: Set of ground truth relevant chunk IDs.
        k_values: List of k values to evaluate. Defaults to [1, 3, 5, 10].

    Returns:
        Dict mapping metric names to values. E.g.:
        {
            "rr": 0.5,
            "recall@5": 0.6,
            "precision@5": 0.4,
            "hit@5": 1.0,
            "ndcg@5": 0.72,
        }
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    results: dict[str, float] = {
        "rr": reciprocal_rank(retrieved_ids, relevant_ids),
    }

    for k in k_values:
        results[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        results[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        results[f"hit@{k}"] = hit_rate(retrieved_ids, relevant_ids, k)
        results[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k)

    return results


def aggregate_metrics(
    per_query_metrics: list[dict[str, float]],
) -> dict[str, float]:
    """Aggregate per-query metrics into means.

    Args:
        per_query_metrics: List of metric dicts from compute_all_retrieval_metrics.

    Returns:
        Dict with mean of each metric across all queries.
    """
    if not per_query_metrics:
        return {}

    all_keys = per_query_metrics[0].keys()
    aggregated: dict[str, float] = {}

    for key in all_keys:
        values = [m[key] for m in per_query_metrics if key in m]
        aggregated[f"mean_{key}"] = sum(values) / len(values) if values else 0.0

    return aggregated
