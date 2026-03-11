"""Evaluation report generator.

Produces human-readable Markdown and machine-readable JSON reports
from evaluation results.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from tests.eval.runners.retrieval_runner import EvalRunResult


def generate_markdown_report(
    result: EvalRunResult,
    title: str = "Retrieval Evaluation Report",
    thresholds: dict[str, float] | None = None,
) -> str:
    """Generate a Markdown evaluation report.

    Args:
        result: EvalRunResult from a retrieval evaluation run.
        title: Report title.
        thresholds: Optional regression thresholds to check against.
            E.g.: {"mean_mrr": 0.5, "mean_recall@5": 0.6}

    Returns:
        Markdown-formatted report string.
    """
    if thresholds is None:
        thresholds = {
            "mean_rr": 0.5,
            "mean_recall@5": 0.6,
            "mean_hit@5": 0.85,
        }

    lines = [
        f"# {title}",
        f"*Generated: {datetime.now().isoformat(timespec='seconds')}*",
        "",
        "## Summary",
        f"- **Questions evaluated**: {len(result.per_query)}",
        f"- **Total latency**: {result.total_latency_ms:.0f}ms",
        f"- **Avg latency/query**: {result.total_latency_ms / max(len(result.per_query), 1):.0f}ms",
        "",
    ]

    # Aggregate metrics
    if result.aggregate:
        lines.append("## Aggregate Metrics")
        lines.append("")
        lines.append("| Metric | Value | Threshold | Status |")
        lines.append("|--------|-------|-----------|--------|")

        for key in sorted(result.aggregate.keys()):
            value = result.aggregate[key]
            threshold = thresholds.get(key)
            if threshold is not None:
                status = "PASS" if value >= threshold else "**FAIL**"
                lines.append(f"| {key} | {value:.4f} | {threshold:.4f} | {status} |")
            else:
                lines.append(f"| {key} | {value:.4f} | - | - |")
        lines.append("")

    # Per-category breakdown
    if result.per_category:
        lines.append("## Per-Category Breakdown")
        lines.append("")
        # Header
        cats = sorted(result.per_category.keys())
        lines.append("| Category | MRR | Recall@5 | Hit@5 | Queries |")
        lines.append("|----------|-----|----------|-------|---------|")
        for cat in cats:
            m = result.per_category[cat]
            count = sum(1 for q in result.per_query if q.category == cat and q.is_answerable)
            lines.append(
                f"| {cat} | {m.get('mean_rr', 0):.3f} | "
                f"{m.get('mean_recall@5', 0):.3f} | "
                f"{m.get('mean_hit@5', 0):.3f} | {count} |"
            )
        lines.append("")

    # Per-difficulty breakdown
    if result.per_difficulty:
        lines.append("## Per-Difficulty Breakdown")
        lines.append("")
        lines.append("| Difficulty | MRR | Recall@5 | Hit@5 | Queries |")
        lines.append("|------------|-----|----------|-------|---------|")
        for diff in ["easy", "medium", "hard"]:
            if diff in result.per_difficulty:
                m = result.per_difficulty[diff]
                count = sum(1 for q in result.per_query if q.difficulty == diff and q.is_answerable)
                lines.append(
                    f"| {diff} | {m.get('mean_rr', 0):.3f} | "
                    f"{m.get('mean_recall@5', 0):.3f} | "
                    f"{m.get('mean_hit@5', 0):.3f} | {count} |"
                )
        lines.append("")

    # Failures (worst performing queries)
    answerable = [q for q in result.per_query if q.is_answerable]
    failures = [q for q in answerable if q.metrics.get("hit@5", 0) == 0.0]
    if failures:
        lines.append(f"## Failures ({len(failures)} queries with Hit@5 = 0)")
        lines.append("")
        for q in failures[:10]:  # Show top 10 failures
            lines.append(f"- **{q.question_id}** [{q.category}/{q.difficulty}]: {q.question}")
            lines.append(f"  - Expected: {q.relevant_ids}")
            lines.append(f"  - Retrieved: {q.retrieved_ids[:5]}")
        lines.append("")

    # Threshold summary
    lines.append("## Regression Gate")
    lines.append("")
    all_pass = True
    for key, threshold in sorted(thresholds.items()):
        value = result.aggregate.get(key, 0)
        passed = value >= threshold
        if not passed:
            all_pass = False
        status = "PASS" if passed else "FAIL"
        lines.append(f"- {key} >= {threshold}: {value:.4f} [{status}]")

    lines.append("")
    lines.append(f"**Overall: {'PASS' if all_pass else 'FAIL'}**")

    return "\n".join(lines)


def generate_json_report(
    result: EvalRunResult,
    include_per_query: bool = True,
) -> str:
    """Generate a JSON evaluation report for programmatic consumption.

    Args:
        result: EvalRunResult from evaluation.
        include_per_query: Whether to include per-query details.

    Returns:
        JSON string.
    """
    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total_questions": len(result.per_query),
            "total_latency_ms": result.total_latency_ms,
        },
        "aggregate": result.aggregate,
        "per_category": result.per_category,
        "per_difficulty": result.per_difficulty,
        "metadata": result.run_metadata,
    }

    if include_per_query:
        report["per_query"] = [
            {
                "id": qr.question_id,
                "question": qr.question,
                "category": qr.category,
                "difficulty": qr.difficulty,
                "retrieved_ids": qr.retrieved_ids,
                "relevant_ids": list(qr.relevant_ids),
                "metrics": qr.metrics,
                "latency_ms": qr.latency_ms,
                "is_answerable": qr.is_answerable,
            }
            for qr in result.per_query
        ]

    return json.dumps(report, indent=2)
