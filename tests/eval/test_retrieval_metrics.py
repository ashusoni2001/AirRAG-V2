"""Tests for retrieval metrics with hand-verified expected values.

Every expected value is computed by hand to ensure metric correctness.
This is the anti-bias guardrail: we verify our metrics match textbook definitions.
"""

import pytest

from tests.eval.metrics.retrieval import (
    reciprocal_rank,
    mrr,
    recall_at_k,
    precision_at_k,
    hit_rate,
    ndcg_at_k,
    compute_all_retrieval_metrics,
    aggregate_metrics,
)


class TestReciprocalRank:
    def test_first_position(self):
        # Relevant doc at rank 1 → RR = 1/1 = 1.0
        assert reciprocal_rank([10, 20, 30], {10}) == 1.0

    def test_second_position(self):
        # Relevant doc at rank 2 → RR = 1/2 = 0.5
        assert reciprocal_rank([10, 20, 30], {20}) == 0.5

    def test_third_position(self):
        # Relevant doc at rank 3 → RR = 1/3
        assert reciprocal_rank([10, 20, 30], {30}) == pytest.approx(1.0 / 3.0)

    def test_no_relevant(self):
        # No relevant doc found → RR = 0.0
        assert reciprocal_rank([10, 20, 30], {99}) == 0.0

    def test_empty_retrieved(self):
        assert reciprocal_rank([], {10}) == 0.0

    def test_multiple_relevant_takes_first(self):
        # Both 20 and 30 are relevant, first hit is rank 2 → RR = 0.5
        assert reciprocal_rank([10, 20, 30], {20, 30}) == 0.5


class TestMRR:
    def test_basic(self):
        # Query 1: relevant at rank 1 → RR = 1.0
        # Query 2: relevant at rank 3 → RR = 1/3
        # MRR = (1.0 + 1/3) / 2 = 2/3
        result = mrr(
            [[10, 20, 30], [10, 20, 30]],
            [{10}, {30}],
        )
        assert result == pytest.approx(2.0 / 3.0)

    def test_perfect(self):
        result = mrr([[1, 2], [3, 4]], [{1}, {3}])
        assert result == 1.0

    def test_all_miss(self):
        result = mrr([[1, 2], [3, 4]], [{99}, {99}])
        assert result == 0.0

    def test_empty(self):
        assert mrr([], []) == 0.0

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="Mismatched lengths"):
            mrr([[1]], [{1}, {2}])


class TestRecallAtK:
    def test_perfect_recall(self):
        # 2 relevant, both in top-3 → recall = 2/2 = 1.0
        assert recall_at_k([10, 20, 30], {10, 20}, k=3) == 1.0

    def test_partial_recall(self):
        # 2 relevant, 1 in top-2 → recall = 1/2 = 0.5
        assert recall_at_k([10, 20, 30], {10, 30}, k=2) == 0.5

    def test_zero_recall(self):
        assert recall_at_k([10, 20, 30], {99}, k=3) == 0.0

    def test_k_larger_than_results(self):
        # k=10 but only 3 results — still just checks what's available
        assert recall_at_k([10, 20, 30], {10, 20}, k=10) == 1.0

    def test_empty_relevant(self):
        assert recall_at_k([10, 20], set(), k=2) == 0.0

    def test_k_one(self):
        # Only top-1 result matters
        assert recall_at_k([10, 20, 30], {20, 30}, k=1) == 0.0
        assert recall_at_k([10, 20, 30], {10, 30}, k=1) == 0.5


class TestPrecisionAtK:
    def test_all_relevant(self):
        # top-2 are [10, 20], both relevant → precision = 2/2 = 1.0
        assert precision_at_k([10, 20, 30], {10, 20}, k=2) == 1.0

    def test_half_relevant(self):
        # top-2 are [10, 20], only 10 is relevant → precision = 1/2 = 0.5
        assert precision_at_k([10, 20, 30], {10}, k=2) == 0.5

    def test_none_relevant(self):
        assert precision_at_k([10, 20, 30], {99}, k=3) == 0.0

    def test_k_zero(self):
        assert precision_at_k([10, 20], {10}, k=0) == 0.0


class TestHitRate:
    def test_hit(self):
        assert hit_rate([10, 20, 30], {20}, k=3) == 1.0

    def test_miss(self):
        assert hit_rate([10, 20, 30], {99}, k=3) == 0.0

    def test_hit_at_k_boundary(self):
        # Relevant doc at exactly position k=2 (0-indexed position 1)
        assert hit_rate([10, 20, 30], {20}, k=2) == 1.0

    def test_miss_beyond_k(self):
        # Relevant doc at position 3, but k=2 → miss
        assert hit_rate([10, 20, 30], {30}, k=2) == 0.0

    def test_empty_relevant(self):
        assert hit_rate([10, 20], set(), k=2) == 0.0


class TestNDCGAtK:
    def test_perfect_single(self):
        # One relevant doc at rank 1 → perfect NDCG
        result = ndcg_at_k([10, 20, 30], {10}, k=3)
        assert result == pytest.approx(1.0)

    def test_relevant_at_end(self):
        # One relevant doc at rank 3 out of 3 → NDCG < 1.0
        result = ndcg_at_k([10, 20, 30], {30}, k=3)
        assert 0.0 < result < 1.0

    def test_no_relevant(self):
        assert ndcg_at_k([10, 20, 30], {99}, k=3) == 0.0

    def test_empty_inputs(self):
        assert ndcg_at_k([], {10}, k=3) == 0.0
        assert ndcg_at_k([10], set(), k=3) == 0.0
        assert ndcg_at_k([10], {10}, k=0) == 0.0

    def test_all_relevant(self):
        # All docs relevant → NDCG = 1.0 (ideal order doesn't matter for binary)
        result = ndcg_at_k([10, 20, 30], {10, 20, 30}, k=3)
        assert result == pytest.approx(1.0)


class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        result = compute_all_retrieval_metrics([10, 20, 30], {10}, k_values=[3, 5])
        expected_keys = {"rr", "recall@3", "precision@3", "hit@3", "ndcg@3",
                         "recall@5", "precision@5", "hit@5", "ndcg@5"}
        assert set(result.keys()) == expected_keys

    def test_default_k_values(self):
        result = compute_all_retrieval_metrics([10, 20, 30], {10})
        # Default k_values = [1, 3, 5, 10]
        assert "recall@1" in result
        assert "recall@5" in result
        assert "recall@10" in result


class TestAggregateMetrics:
    def test_mean_computation(self):
        metrics = [
            {"rr": 1.0, "recall@5": 1.0},
            {"rr": 0.5, "recall@5": 0.5},
        ]
        result = aggregate_metrics(metrics)
        assert result["mean_rr"] == pytest.approx(0.75)
        assert result["mean_recall@5"] == pytest.approx(0.75)

    def test_empty(self):
        assert aggregate_metrics([]) == {}
