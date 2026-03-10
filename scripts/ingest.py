"""Batch ingest documents with progress tracking and VRAM-safe defaults.

Usage:
    python scripts/ingest.py                          # ingest all from default data dir
    python scripts/ingest.py path/to/file.pdf         # ingest a single file
    python scripts/ingest.py --backend docling --quality standard path/to/dir/
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from airrag.config import AirRAGConfig
from airrag.index.embedder import create_embedder
from airrag.index.indexer import Indexer
from airrag.store.knowledge_store import KnowledgeStore

SUPPORTED_EXTS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
    ".html", ".htm", ".md", ".txt",
    ".png", ".jpg", ".jpeg", ".tiff",
    ".tex", ".adoc", ".xml", ".json",
}

DEFAULT_DATA_DIR = Path(r"A:\ML_WORK\ML_WORK\Data_for_AirRag")


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def collect_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTS else []
    files = []
    for ext in SUPPORTED_EXTS:
        files.extend(sorted(path.glob(f"*{ext}")))
    return files


def main():
    parser = argparse.ArgumentParser(description="AirRAG batch document ingestion")
    parser.add_argument("path", nargs="?", default=str(DEFAULT_DATA_DIR),
                        help="File or directory to ingest")
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "docling", "marker", "pdfplumber"],
                        help="Parser backend (default: auto)")
    parser.add_argument("--quality", default="standard",
                        choices=["fast", "standard", "full"],
                        help="Parse quality for Docling (default: standard)")
    args = parser.parse_args()

    setup_logging()
    log = logging.getLogger("ingest")

    # Load config
    config_path = Path(__file__).parent.parent / "airrag.toml"
    config = AirRAGConfig.from_toml(config_path) if config_path.exists() else AirRAGConfig.default()

    # Init pipeline
    log.info("Initializing embedder...")
    embedder = create_embedder(
        model_name=config.embedder.model_name,
        device=config.embedder.device,
        cache_dir=config.embedder.cache_dir,
    )

    store = KnowledgeStore(config.storage.knowledge_db)
    store.connect(embedding_dim=embedder.dimension)
    indexer = Indexer(config, store, embedder)

    # Collect files
    target = Path(args.path)
    if not target.exists():
        log.error(f"Path not found: {target}")
        sys.exit(1)

    files = collect_files(target)
    if not files:
        log.error(f"No supported documents found in {target}")
        sys.exit(1)

    log.info(f"Found {len(files)} document(s) to ingest:")
    total_size = 0
    for f in files:
        sz = f.stat().st_size
        total_size += sz
        log.info(f"  {f.name} ({sz / 1024 / 1024:.1f} MB)")
    log.info(f"Total size: {total_size / 1024 / 1024:.1f} MB")

    # Ingest one by one (sequential = VRAM safe)
    t_start = time.perf_counter()
    results = []

    for i, f in enumerate(files, 1):
        log.info(f"\n{'='*60}")
        log.info(f"[{i}/{len(files)}] Ingesting: {f.name}")
        log.info(f"{'='*60}")
        t0 = time.perf_counter()

        try:
            doc = indexer.index_document(f, parser_backend=args.backend, parser_quality=args.quality)
            elapsed = time.perf_counter() - t0
            results.append((f.name, doc.num_pages, doc.num_chunks, elapsed, None))
            log.info(f"Done: {doc.num_chunks} chunks, {doc.num_pages} pages in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.perf_counter() - t0
            results.append((f.name, 0, 0, elapsed, str(e)))
            log.error(f"FAILED: {e}")

    total_time = time.perf_counter() - t_start

    # Summary
    print(f"\n{'='*60}")
    print(f"INGESTION COMPLETE — {total_time:.1f}s total")
    print(f"{'='*60}")
    print(f"{'File':<45} {'Pages':>6} {'Chunks':>7} {'Time':>8} {'Status'}")
    print("-" * 80)
    for name, pages, chunks, t, err in results:
        status = "OK" if err is None else f"FAIL: {err[:30]}"
        print(f"{name:<45} {pages:>6} {chunks:>7} {t:>7.1f}s {status}")
    print("-" * 80)
    total_chunks = sum(c for _, _, c, _, e in results if e is None)
    total_pages = sum(p for _, p, _, _, e in results if e is None)
    ok = sum(1 for *_, e in results if e is None)
    fail = sum(1 for *_, e in results if e is not None)
    print(f"Total: {ok} succeeded, {fail} failed | {total_pages} pages, {total_chunks} chunks")


if __name__ == "__main__":
    main()
