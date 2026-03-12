"""Audit ground truth chunk quality.

For each sampled question, displays the question and all GT chunk texts
so they can be manually reviewed for relevance (PRIMARY vs TANGENTIAL).

Also computes automatic statistics:
- GT chunks per question distribution
- How many GT chunks are far from the highest-scoring chunk (position gap)
- Recall@5 breakdown by GT chunk count

Usage:
    cd AirRag-v2
    python -m tests.eval.scripts.audit_ground_truth
    python -m tests.eval.scripts.audit_ground_truth --sample 10 --doc je
    python -m tests.eval.scripts.audit_ground_truth --stats-only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from airrag.config import AirRAGConfig
from airrag.store.knowledge_store import KnowledgeStore

DATASET_PATH = Path(__file__).resolve().parents[1] / "datasets" / "questions.json"
REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "baseline_report.json"


def load_data():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = [q for q in data["questions"] if q.get("is_answerable", True)]
    return questions


def load_baseline():
    if not REPORT_PATH.exists():
        return {}
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)
    return {q["id"]: q for q in report.get("per_query", [])}


def print_stats(questions: list[dict], baseline: dict):
    """Print automatic statistics about GT quality."""
    print("=" * 70)
    print("GROUND TRUTH STATISTICS")
    print("=" * 70)

    # Distribution of GT chunks per question
    chunk_counts = [len(q.get("expected_chunk_ids", [])) for q in questions]
    counter = Counter(chunk_counts)

    print(f"\nTotal answerable questions: {len(questions)}")
    print(f"Total GT chunk IDs: {sum(chunk_counts)}")
    print(f"Average GT chunks/question: {sum(chunk_counts)/len(questions):.1f}")
    print(f"\nGT chunks per question distribution:")
    for count in sorted(counter.keys()):
        pct = counter[count] / len(questions) * 100
        bar = "#" * int(pct / 2)
        print(f"  {count} chunks: {counter[count]:3d} questions ({pct:4.1f}%) {bar}")

    # Position spread analysis
    print(f"\nPosition spread analysis (distance between GT chunks):")
    spreads = []
    for q in questions:
        ids = sorted(q.get("expected_chunk_ids", []))
        if len(ids) >= 2:
            spread = ids[-1] - ids[0]
            spreads.append((q["id"], spread, len(ids)))

    if spreads:
        spreads.sort(key=lambda x: x[1], reverse=True)
        avg_spread = sum(s[1] for s in spreads) / len(spreads)
        print(f"  Average spread: {avg_spread:.0f} positions")
        print(f"  Max spread: {spreads[0][1]} positions ({spreads[0][0]})")
        print(f"\n  Top 10 widest spreads:")
        for qid, spread, count in spreads[:10]:
            print(f"    {qid}: {spread} positions across {count} chunks")

    # Recall@5 by chunk count (from baseline)
    if baseline:
        print(f"\nRecall@5 by GT chunk count (from baseline report):")
        by_count: dict[int, list[float]] = {}
        for q in questions:
            qid = q["id"]
            n_gt = len(q.get("expected_chunk_ids", []))
            if qid in baseline:
                r5 = baseline[qid].get("metrics", {}).get("recall@5", 0)
                by_count.setdefault(n_gt, []).append(r5)

        for count in sorted(by_count.keys()):
            vals = by_count[count]
            avg = sum(vals) / len(vals)
            print(f"  {count} GT chunks: avg Recall@5 = {avg:.3f} ({len(vals)} questions)")

    # Questions where pipeline found rank-1 hit but recall is low
    if baseline:
        print(f"\nQuestions with rank-1 hit but Recall@5 < 0.5:")
        count = 0
        for q in questions:
            qid = q["id"]
            if qid in baseline:
                metrics = baseline[qid].get("metrics", {})
                rr = metrics.get("rr", 0)
                r5 = metrics.get("recall@5", 0)
                n_gt = len(q.get("expected_chunk_ids", []))
                if rr >= 1.0 and r5 < 0.5 and n_gt >= 3:
                    count += 1
                    if count <= 15:
                        print(f"  {qid}: RR=1.0, Recall@5={r5:.2f}, GT chunks={n_gt}")
        print(f"  Total: {count} questions (perfect rank-1 but low recall)")


def audit_questions(questions: list[dict], store: KnowledgeStore,
                    baseline: dict, sample: int, doc_filter: str | None):
    """Display questions and GT chunks for manual review."""
    # Filter by document prefix
    if doc_filter:
        questions = [q for q in questions if q["id"].startswith(doc_filter)]

    # Sample
    if sample and sample < len(questions):
        import random
        random.seed(42)
        questions = random.sample(questions, sample)

    print(f"\nAuditing {len(questions)} questions...")
    print("=" * 70)

    for i, q in enumerate(questions):
        qid = q["id"]
        gt_ids = q.get("expected_chunk_ids", [])

        print(f"\n{'─' * 70}")
        print(f"[{i+1}/{len(questions)}] {qid}")
        print(f"  Category: {q['category']} | Difficulty: {q['difficulty']}")
        print(f"  Question: {q['question']}")
        print(f"  Keywords: {q.get('expected_keywords', [])}")
        print(f"  Reference: {q.get('reference_answer', '')[:150]}...")
        print(f"  GT chunk IDs ({len(gt_ids)}): {gt_ids}")

        # Baseline retrieval info
        if qid in baseline:
            metrics = baseline[qid].get("metrics", {})
            retrieved = baseline[qid].get("retrieved_ids", [])
            print(f"  Baseline: RR={metrics.get('rr', 0):.2f}, "
                  f"Recall@5={metrics.get('recall@5', 0):.2f}, "
                  f"Hit@5={metrics.get('hit@5', 0):.0f}")
            print(f"  Retrieved top-5: {retrieved[:5]}")

        # Fetch and display GT chunks
        if gt_ids:
            chunks = store.get_chunks(gt_ids)
            sorted_ids = sorted(gt_ids)

            for cid in sorted_ids:
                if cid in chunks:
                    chunk = chunks[cid]
                    text = chunk.text[:300].replace("\n", " ")
                    in_retrieved = ""
                    if qid in baseline:
                        ret = baseline[qid].get("retrieved_ids", [])
                        if cid in ret:
                            rank = ret.index(cid) + 1
                            in_retrieved = f" [RETRIEVED at rank {rank}]"
                        else:
                            in_retrieved = " [NOT RETRIEVED]"

                    # Distance from first GT chunk
                    dist = abs(cid - sorted_ids[0])
                    dist_marker = f" (distance={dist})" if dist > 0 else ""

                    print(f"\n  CHUNK {cid}{dist_marker}{in_retrieved}:")
                    print(f"    Source: {chunk.source}, Page: {chunk.page_number}")
                    print(f"    Text: {text}...")
                else:
                    print(f"\n  CHUNK {cid}: NOT FOUND IN STORE")

        print()


def main():
    parser = argparse.ArgumentParser(description="Audit ground truth chunk quality")
    parser.add_argument("--sample", type=int, default=30,
                        help="Number of questions to audit (default: 30)")
    parser.add_argument("--doc", type=str, default=None,
                        help="Filter by doc prefix: 'je_', 'ml_', 'pa_'")
    parser.add_argument("--stats-only", action="store_true",
                        help="Only show statistics, no per-question audit")
    args = parser.parse_args()

    questions = load_data()
    baseline = load_baseline()

    print_stats(questions, baseline)

    if not args.stats_only:
        config = AirRAGConfig.default()
        store = KnowledgeStore(config.storage.knowledge_db)
        store.connect()
        audit_questions(questions, store, baseline, args.sample, args.doc)
        store.close()


if __name__ == "__main__":
    main()
