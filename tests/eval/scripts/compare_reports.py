"""Compare two eval JSON reports and produce a diff analysis.

Loads two baseline_report.json files, computes per-metric deltas,
identifies per-query regressions/improvements, and recommends ACCEPT/REVERT.

Usage:
    cd AirRag-v2
    python -m tests.eval.scripts.compare_reports before.json after.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Immutable quality thresholds — NEVER lower these
THRESHOLDS = {
    "mean_rr": 0.5,
    "mean_recall@5": 0.6,
    "mean_hit@5": 0.85,
}


def load_report(path: str | Path) -> dict:
    """Load a JSON eval report."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_aggregate(before: dict, after: dict) -> list[dict]:
    """Compare aggregate metrics between two reports."""
    rows = []
    all_keys = sorted(set(before.get("aggregate", {}).keys()) |
                      set(after.get("aggregate", {}).keys()))

    for key in all_keys:
        b_val = before.get("aggregate", {}).get(key)
        a_val = after.get("aggregate", {}).get(key)
        if b_val is None or a_val is None:
            continue

        delta = a_val - b_val
        pct = (delta / b_val * 100) if b_val != 0 else 0.0

        if abs(delta) < 0.0001:
            verdict = "SAME"
        elif delta > 0:
            verdict = "IMPROVED"
        else:
            verdict = "REGRESSED"

        rows.append({
            "metric": key,
            "before": b_val,
            "after": a_val,
            "delta": delta,
            "pct_change": pct,
            "verdict": verdict,
            "threshold": THRESHOLDS.get(key),
        })

    return rows


def compare_per_category(before: dict, after: dict) -> list[dict]:
    """Compare per-category metrics."""
    rows = []
    key_metrics = ["mean_rr", "mean_recall@5", "mean_hit@5"]

    all_cats = sorted(set(before.get("per_category", {}).keys()) |
                      set(after.get("per_category", {}).keys()))

    for cat in all_cats:
        b_cat = before.get("per_category", {}).get(cat, {})
        a_cat = after.get("per_category", {}).get(cat, {})

        for metric in key_metrics:
            b_val = b_cat.get(metric)
            a_val = a_cat.get(metric)
            if b_val is None or a_val is None:
                continue

            delta = a_val - b_val
            rows.append({
                "category": cat,
                "metric": metric,
                "before": b_val,
                "after": a_val,
                "delta": delta,
            })

    return rows


def compare_per_query(before: dict, after: dict) -> dict:
    """Identify per-query regressions and improvements.

    Focuses on hit@5 changes (binary: 0 or 1).
    """
    b_queries = {q["id"]: q for q in before.get("per_query", [])}
    a_queries = {q["id"]: q for q in after.get("per_query", [])}

    regressions = []  # queries that went from hit=1 to hit=0
    improvements = []  # queries that went from hit=0 to hit=1

    common_ids = sorted(set(b_queries.keys()) & set(a_queries.keys()))

    for qid in common_ids:
        b_hit = b_queries[qid].get("metrics", {}).get("hit@5", 0)
        a_hit = a_queries[qid].get("metrics", {}).get("hit@5", 0)

        if b_hit >= 1.0 and a_hit < 1.0:
            regressions.append({
                "id": qid,
                "question": b_queries[qid].get("question", "")[:80],
                "category": b_queries[qid].get("category", ""),
            })
        elif b_hit < 1.0 and a_hit >= 1.0:
            improvements.append({
                "id": qid,
                "question": a_queries[qid].get("question", "")[:80],
                "category": a_queries[qid].get("category", ""),
            })

    return {
        "regressions": regressions,
        "improvements": improvements,
        "net": len(improvements) - len(regressions),
    }


def recommend(aggregate_rows: list[dict], per_query: dict) -> str:
    """Generate ACCEPT/REVERT recommendation."""
    # Rule 1: No metric may drop below its immutable threshold
    for row in aggregate_rows:
        threshold = row.get("threshold")
        if threshold is not None and row["after"] < threshold:
            if row["before"] >= threshold:
                return (
                    f"REVERT — {row['metric']} dropped below threshold "
                    f"({row['after']:.4f} < {threshold})"
                )

    # Rule 2: If a currently-passing threshold would fail, REVERT
    for row in aggregate_rows:
        threshold = row.get("threshold")
        if threshold is not None:
            was_passing = row["before"] >= threshold
            now_failing = row["after"] < threshold
            if was_passing and now_failing:
                return (
                    f"REVERT — {row['metric']} regressed from PASS to FAIL "
                    f"({row['before']:.4f} → {row['after']:.4f})"
                )

    # Rule 3: Net regressions must be fewer than net improvements
    if per_query["net"] < 0:
        return (
            f"REVERT — net negative: {len(per_query['regressions'])} regressions "
            f"vs {len(per_query['improvements'])} improvements"
        )

    # Check if any key metric improved
    key_improved = any(
        row["delta"] > 0.001
        for row in aggregate_rows
        if row["metric"] in THRESHOLDS
    )

    if key_improved:
        return "ACCEPT — key metrics improved with no threshold violations"

    # No key improvement but no regression either
    return "NEUTRAL — no significant change in key metrics"


def format_report(
    aggregate_rows: list[dict],
    category_rows: list[dict],
    per_query: dict,
    recommendation: str,
) -> str:
    """Format comparison as Markdown."""
    lines = ["# Eval Report Comparison", ""]

    # Aggregate table
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append("| Metric | Before | After | Delta | Change | Verdict |")
    lines.append("|--------|--------|-------|-------|--------|---------|")

    for row in aggregate_rows:
        sign = "+" if row["delta"] >= 0 else ""
        threshold_marker = ""
        if row.get("threshold"):
            passed_before = row["before"] >= row["threshold"]
            passed_after = row["after"] >= row["threshold"]
            if passed_before and not passed_after:
                threshold_marker = " **BROKE GATE**"
            elif not passed_before and passed_after:
                threshold_marker = " **FIXED GATE**"

        lines.append(
            f"| {row['metric']} "
            f"| {row['before']:.4f} "
            f"| {row['after']:.4f} "
            f"| {sign}{row['delta']:.4f} "
            f"| {sign}{row['pct_change']:.1f}% "
            f"| {row['verdict']}{threshold_marker} |"
        )

    # Per-category table
    if category_rows:
        lines.append("")
        lines.append("## Per-Category Changes (Key Metrics)")
        lines.append("")
        lines.append("| Category | Metric | Before | After | Delta |")
        lines.append("|----------|--------|--------|-------|-------|")

        for row in category_rows:
            sign = "+" if row["delta"] >= 0 else ""
            if abs(row["delta"]) > 0.01:  # Only show significant changes
                lines.append(
                    f"| {row['category']} "
                    f"| {row['metric']} "
                    f"| {row['before']:.4f} "
                    f"| {row['after']:.4f} "
                    f"| {sign}{row['delta']:.4f} |"
                )

    # Per-query changes
    lines.append("")
    lines.append("## Per-Query Hit@5 Changes")
    lines.append("")

    if per_query["improvements"]:
        lines.append(f"**Improvements ({len(per_query['improvements'])} queries gained Hit@5):**")
        for q in per_query["improvements"]:
            lines.append(f"- **{q['id']}** [{q['category']}]: {q['question']}")
        lines.append("")

    if per_query["regressions"]:
        lines.append(f"**Regressions ({len(per_query['regressions'])} queries lost Hit@5):**")
        for q in per_query["regressions"]:
            lines.append(f"- **{q['id']}** [{q['category']}]: {q['question']}")
        lines.append("")

    lines.append(f"**Net: {per_query['net']:+d}**")

    # Recommendation
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    lines.append(f"**{recommendation}**")

    return "\n".join(lines)


def main():
    if len(sys.argv) < 3:
        print("Usage: python -m tests.eval.scripts.compare_reports <before.json> <after.json>")
        sys.exit(1)

    before_path = Path(sys.argv[1])
    after_path = Path(sys.argv[2])

    if not before_path.exists():
        print(f"Error: {before_path} not found")
        sys.exit(1)
    if not after_path.exists():
        print(f"Error: {after_path} not found")
        sys.exit(1)

    print(f"Comparing: {before_path.name} -> {after_path.name}")
    print()

    before = load_report(before_path)
    after = load_report(after_path)

    aggregate_rows = compare_aggregate(before, after)
    category_rows = compare_per_category(before, after)
    per_query = compare_per_query(before, after)
    rec = recommend(aggregate_rows, per_query)

    report = format_report(aggregate_rows, category_rows, per_query, rec)
    print(report)

    # Save comparison report
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(exist_ok=True)
    comp_path = reports_dir / "comparison_report.md"
    comp_path.write_text(report, encoding="utf-8")
    print(f"\nSaved to: {comp_path}")


if __name__ == "__main__":
    main()
