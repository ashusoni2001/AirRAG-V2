"""Generate baseline evaluation report.

Runs the full retrieval evaluation (with reranker) and saves:
1. Markdown report to tests/eval/reports/baseline_report.md
2. JSON report to tests/eval/reports/baseline_report.json

Usage:
    cd AirRag-v2
    python -m tests.eval.scripts.run_baseline
"""

from __future__ import annotations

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


def main():
    REPORTS_DIR.mkdir(exist_ok=True)

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(DATASET_PATH)
    warnings = validate_dataset_completeness(dataset)
    for w in warnings:
        print(f"  Warning: {w}")

    # Init pipeline
    print("Initializing pipeline...")
    config = AirRAGConfig.default()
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
    )
    result = runner.run(dataset, answerable_only=True)

    # Generate reports
    md_report = generate_markdown_report(result, thresholds=THRESHOLDS)
    json_report = generate_json_report(result)

    md_path = REPORTS_DIR / "baseline_report.md"
    json_path = REPORTS_DIR / "baseline_report.json"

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
