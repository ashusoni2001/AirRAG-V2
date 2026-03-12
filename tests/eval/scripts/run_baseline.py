"""Generate baseline evaluation report.

Runs the full retrieval evaluation (with reranker) and saves:
1. Markdown report to tests/eval/reports/baseline_report.md
2. JSON report to tests/eval/reports/baseline_report.json

Usage:
    cd AirRag-v2
    python -m tests.eval.scripts.run_baseline
    python -m tests.eval.scripts.run_baseline --rerank_top_k 30 --final_top_k 8
    python -m tests.eval.scripts.run_baseline --output_prefix experiment1
"""

from __future__ import annotations

import argparse
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from airrag.config import AirRAGConfig
from airrag.index.embedder import create_embedder
from airrag.retrieve.reranker import create_reranker
from airrag.retrieve.retriever import HybridRetriever
from airrag.store.knowledge_store import KnowledgeStore

from tests.eval.dataset import load_dataset, validate_dataset_completeness
from tests.eval.runners.retrieval_runner import RetrievalRunner
from tests.eval.runners.report import generate_markdown_report, generate_json_report


DATASET_PATH = Path(__file__).resolve().parents[1] / "datasets" / "questions.json"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

# Quality targets (do not lower — fix pipeline instead)
THRESHOLDS = {
    "mean_rr": 0.5,
    "mean_recall@5": 0.6,
    "mean_hit@5": 0.85,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation baseline")
    parser.add_argument("--rerank_top_k", type=int, default=None,
                        help="Override retriever rerank_top_k (default: config value)")
    parser.add_argument("--final_top_k", type=int, default=None,
                        help="Override retriever final_top_k (default: config value)")
    parser.add_argument("--bm25_top_k", type=int, default=None,
                        help="Override retriever bm25_top_k (default: config value)")
    parser.add_argument("--dense_top_k", type=int, default=None,
                        help="Override retriever dense_top_k (default: config value)")
    parser.add_argument("--min_relevance_score", type=float, default=None,
                        help="Override min_relevance_score (default: config value)")
    parser.add_argument("--output_prefix", type=str, default="baseline",
                        help="Report filename prefix (default: baseline)")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Path to dataset JSON (default: questions.json)")
    parser.add_argument("--doc", type=str, default=None,
                        help="Filter to questions with ID prefix (e.g., 'pa_' for testing.pdf)")
    return parser.parse_args()


def main():
    args = parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)

    # Load dataset
    dataset_path = Path(args.dataset) if args.dataset else DATASET_PATH
    print(f"Loading dataset from {dataset_path.name}...")
    dataset = load_dataset(dataset_path)

    # Filter by document prefix if specified
    if args.doc:
        prefix = args.doc
        original_count = len(dataset.questions)
        dataset.questions = [q for q in dataset.questions if q.id.startswith(prefix)]
        print(f"  Filtered to '{prefix}*': {len(dataset.questions)}/{original_count} questions")

    warnings = validate_dataset_completeness(dataset)
    for w in warnings:
        print(f"  Warning: {w}")

    # Init pipeline with optional overrides
    print("Initializing pipeline...")
    config = AirRAGConfig.default()

    # Apply CLI overrides to retriever config
    overrides = {}
    if args.rerank_top_k is not None:
        config.retriever.rerank_top_k = args.rerank_top_k
        overrides["rerank_top_k"] = args.rerank_top_k
    if args.final_top_k is not None:
        config.retriever.final_top_k = args.final_top_k
        overrides["final_top_k"] = args.final_top_k
    if args.bm25_top_k is not None:
        config.retriever.bm25_top_k = args.bm25_top_k
        overrides["bm25_top_k"] = args.bm25_top_k
    if args.dense_top_k is not None:
        config.retriever.dense_top_k = args.dense_top_k
        overrides["dense_top_k"] = args.dense_top_k
    if args.min_relevance_score is not None:
        config.retriever.min_relevance_score = args.min_relevance_score
        overrides["min_relevance_score"] = args.min_relevance_score

    if overrides:
        print(f"  Config overrides: {overrides}")

    store = KnowledgeStore(config.storage.knowledge_db)
    store.connect()

    embedder = create_embedder(
        model_name=config.embedder.model_name,
        device=config.embedder.device,
    )
    retriever = HybridRetriever(store, config.retriever)
    reranker = create_reranker(config.reranker)

    # Run evaluation
    print("Running retrieval evaluation (with reranker)...")
    runner = RetrievalRunner(
        retriever=retriever,
        embedder=embedder,
        reranker=reranker,
        k_values=[1, 3, 5, 10],
        rerank_top_k=config.retriever.rerank_top_k,
    )
    result = runner.run(dataset, answerable_only=True)

    # Generate reports
    md_report = generate_markdown_report(result, thresholds=THRESHOLDS)
    json_report = generate_json_report(result)

    prefix = args.output_prefix
    md_path = REPORTS_DIR / f"{prefix}_report.md"
    json_path = REPORTS_DIR / f"{prefix}_report.json"

    md_path.write_text(md_report, encoding="utf-8")
    json_path.write_text(json_report, encoding="utf-8")

    print(f"\nReports saved:")
    print(f"  Markdown: {md_path}")
    print(f"  JSON:     {json_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(md_report)

    store.close()


if __name__ == "__main__":
    main()
