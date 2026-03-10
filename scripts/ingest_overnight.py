"""Overnight batch ingestion: ingest PDFs one-by-one with DB backup after each.

Run-and-forget script. Takes a DB backup after each document so partial
progress is never lost. Logs to both console and file.

Usage:
    python scripts/ingest_overnight.py
    python scripts/ingest_overnight.py --backend docling --quality standard
    python scripts/ingest_overnight.py --backend pdfplumber
    python scripts/ingest_overnight.py --files jane-eyre-charlotte-bronte.pdf testing.pdf
"""

from __future__ import annotations

import argparse
import gc
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

DATA_DIR = Path(r"A:\ML_WORK\ML_WORK\Data_for_AirRag")
BACKUP_ROOT = DATA_DIR / "backups"
PROJECT_ROOT = Path(__file__).parent.parent

# DB paths relative to project root (matches airrag.toml)
DB_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_DB = DB_DIR / "knowledge.db"
LANCE_DIR = DB_DIR / "lance_knowledge"
STATE_DB = DB_DIR / "state.db"

LOG_FILE = PROJECT_ROOT / "ingest_overnight.log"


def setup_logging():
    """Log to both console and file so you can check progress remotely."""
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(console)

    # File handler (append mode — survives across runs)
    file_handler = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(file_handler)


def backup_db(doc_name: str, store, log: logging.Logger) -> Path:
    """Copy the entire data/ directory to a timestamped backup folder.

    Forces a WAL checkpoint first so the backup is consistent.

    Structure: Data_for_AirRag/backups/<doc_name>_<timestamp>/
        ├── knowledge.db
        ├── lance_knowledge/  (full copy)
        └── state.db
    """
    # Checkpoint WAL so all data is flushed to the main DB file
    try:
        store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        log.info("  WAL checkpoint completed (data flushed to DB)")
    except Exception as e:
        log.warning(f"  WAL checkpoint failed: {e} (backup may be slightly stale)")

    safe_name = doc_name.replace(" ", "_").replace(".", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = BACKUP_ROOT / f"{safe_name}_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    copied = []

    # SQLite files
    for db_file in [KNOWLEDGE_DB, STATE_DB]:
        if db_file.exists():
            dest = backup_dir / db_file.name
            shutil.copy2(str(db_file), str(dest))
            size_mb = dest.stat().st_size / 1024 / 1024
            copied.append(f"{db_file.name} ({size_mb:.1f} MB)")

    # WAL/SHM files (in case checkpoint didn't fully truncate)
    for suffix in ["-wal", "-shm"]:
        for db_file in [KNOWLEDGE_DB, STATE_DB]:
            wal = db_file.parent / (db_file.name + suffix)
            if wal.exists():
                shutil.copy2(str(wal), str(backup_dir / wal.name))

    # LanceDB directory (full copy)
    if LANCE_DIR.exists():
        lance_dest = backup_dir / "lance_knowledge"
        shutil.copytree(str(LANCE_DIR), str(lance_dest), dirs_exist_ok=True)
        lance_size = sum(f.stat().st_size for f in lance_dest.rglob("*") if f.is_file())
        copied.append(f"lance_knowledge/ ({lance_size / 1024 / 1024:.1f} MB)")

    log.info(f"Backup saved to: {backup_dir}")
    for c in copied:
        log.info(f"  {c}")

    return backup_dir


def clear_gpu_memory(log: logging.Logger):
    """Force GPU memory cleanup between documents."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated() / 1024 / 1024
            log.info(f"GPU cache cleared. VRAM in use: {allocated:.0f} MB")
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description="Overnight batch ingestion with DB backups")
    parser.add_argument("--backend", default="docling",
                        choices=["auto", "docling", "marker", "pdfplumber"],
                        help="Parser backend (default: docling)")
    parser.add_argument("--quality", default="standard",
                        choices=["fast", "standard", "full"],
                        help="Parse quality for Docling (default: standard)")
    parser.add_argument("--files", nargs="*",
                        help="Specific filenames to ingest (default: all PDFs in data dir)")
    parser.add_argument("--clean", action="store_true",
                        help="Delete existing data/ before starting fresh")
    args = parser.parse_args()

    setup_logging()
    log = logging.getLogger("ingest_overnight")

    log.info("=" * 70)
    log.info("OVERNIGHT INGESTION STARTED")
    log.info(f"Backend: {args.backend} | Quality: {args.quality}")
    log.info(f"Data dir: {DATA_DIR}")
    log.info(f"DB dir: {DB_DIR}")
    log.info(f"Backup dir: {BACKUP_ROOT}")
    log.info(f"Log file: {LOG_FILE}")
    log.info("=" * 70)

    # Collect files
    if args.files:
        pdf_files = [DATA_DIR / f for f in args.files]
        missing = [f for f in pdf_files if not f.exists()]
        if missing:
            log.error(f"Files not found: {[str(f) for f in missing]}")
            sys.exit(1)
    else:
        pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        log.error("No PDF files found")
        sys.exit(1)

    log.info(f"Documents to ingest ({len(pdf_files)}):")
    for f in pdf_files:
        size_mb = f.stat().st_size / 1024 / 1024
        log.info(f"  {f.name} ({size_mb:.1f} MB)")

    # Clean start if requested
    if args.clean:
        if DB_DIR.exists():
            log.warning(f"Deleting existing database: {DB_DIR}")
            shutil.rmtree(str(DB_DIR), ignore_errors=True)
            log.info("Database deleted")

    # Initialize pipeline
    from airrag.config import AirRAGConfig
    from airrag.index.embedder import create_embedder
    from airrag.index.indexer import Indexer
    from airrag.store.knowledge_store import KnowledgeStore

    config_path = PROJECT_ROOT / "airrag.toml"
    config = AirRAGConfig.from_toml(config_path) if config_path.exists() else AirRAGConfig.default()

    log.info("Loading embedder model...")
    t_init = time.perf_counter()
    embedder = create_embedder(
        model_name=config.embedder.model_name,
        device=config.embedder.device,
        cache_dir=config.embedder.cache_dir,
    )
    log.info(f"Embedder ready: {config.embedder.model_name}, dim={embedder.dimension}, "
             f"loaded in {time.perf_counter() - t_init:.1f}s")

    # Resolve relative DB path against project root (not CWD)
    knowledge_db_path = Path(config.storage.knowledge_db)
    if not knowledge_db_path.is_absolute():
        knowledge_db_path = PROJECT_ROOT / knowledge_db_path

    store = KnowledgeStore(str(knowledge_db_path))
    store.connect(embedding_dim=embedder.dimension)
    indexer = Indexer(config, store, embedder)

    # Show existing state
    existing_docs = store.list_documents()
    existing_chunks = store.count_chunks()
    log.info(f"Existing DB state: {len(existing_docs)} documents, {existing_chunks} chunks")
    for d in existing_docs:
        log.info(f"  [{d.id}] {d.filename} — {d.num_chunks} chunks, {d.num_pages} pages")

    # Ingest one by one
    t_total = time.perf_counter()
    results = []

    for i, pdf_path in enumerate(pdf_files, 1):
        log.info("")
        log.info("=" * 70)
        log.info(f"[{i}/{len(pdf_files)}] STARTING: {pdf_path.name}")
        log.info(f"  Size: {pdf_path.stat().st_size / 1024 / 1024:.1f} MB")
        log.info(f"  Backend: {args.backend} | Quality: {args.quality}")
        log.info("=" * 70)

        t_doc = time.perf_counter()

        try:
            doc = indexer.index_document(
                pdf_path,
                parser_backend=args.backend,
                parser_quality=args.quality,
            )
            doc_time = time.perf_counter() - t_doc

            log.info("")
            log.info(f"COMPLETED: {pdf_path.name}")
            log.info(f"  Pages: {doc.num_pages}")
            log.info(f"  Chunks: {doc.num_chunks}")
            log.info(f"  Time: {doc_time:.1f}s ({doc_time / 60:.1f} min)")

            # Verify the data is actually there
            doc_chunks = store.count_chunks_for_doc(doc.id)
            if doc_chunks != doc.num_chunks:
                log.error(
                    f"  INTEGRITY WARNING: Expected {doc.num_chunks} chunks but "
                    f"LanceDB has {doc_chunks} for this document!"
                )

            results.append({
                "file": pdf_path.name,
                "pages": doc.num_pages,
                "chunks": doc.num_chunks,
                "verified_chunks": doc_chunks,
                "time": doc_time,
                "error": None,
            })

            # Backup DB after successful ingestion
            log.info(f"  Backing up database...")
            backup_dir = backup_db(pdf_path.stem, store, log)

        except Exception as e:
            doc_time = time.perf_counter() - t_doc
            log.error(f"FAILED: {pdf_path.name} after {doc_time:.1f}s")
            log.error(f"  Error: {type(e).__name__}: {e}", exc_info=True)

            results.append({
                "file": pdf_path.name,
                "pages": 0,
                "chunks": 0,
                "verified_chunks": 0,
                "time": doc_time,
                "error": str(e),
            })

            # Still backup on failure (partial data may exist)
            log.info(f"  Backing up database (post-failure snapshot)...")
            backup_db(f"{pdf_path.stem}_FAILED", store, log)

        # Clear GPU memory between documents
        clear_gpu_memory(log)

    total_time = time.perf_counter() - t_total

    # Final summary
    log.info("")
    log.info("=" * 70)
    log.info("OVERNIGHT INGESTION COMPLETE")
    log.info(f"Total time: {total_time:.1f}s ({total_time / 60:.1f} min)")
    log.info("=" * 70)
    log.info("")
    log.info(f"{'File':<50} {'Pages':>6} {'Chunks':>7} {'Verified':>9} {'Time':>10} {'Status'}")
    log.info("-" * 95)

    for r in results:
        if r["error"]:
            status = f"FAIL: {r['error'][:25]}"
        elif r["verified_chunks"] != r["chunks"]:
            status = f"WARN: {r['verified_chunks']}/{r['chunks']} verified"
        else:
            status = "OK"

        time_str = f"{r['time']:.1f}s ({r['time']/60:.1f}m)"
        log.info(f"{r['file']:<50} {r['pages']:>6} {r['chunks']:>7} {r['verified_chunks']:>9} {time_str:>10} {status}")

    log.info("-" * 95)

    ok = sum(1 for r in results if r["error"] is None)
    fail = sum(1 for r in results if r["error"] is not None)
    total_chunks = sum(r["chunks"] for r in results if r["error"] is None)
    total_pages = sum(r["pages"] for r in results if r["error"] is None)
    log.info(f"Result: {ok} succeeded, {fail} failed | {total_pages} pages, {total_chunks} chunks")

    # Final DB state
    final_docs = store.list_documents()
    final_chunks = store.count_chunks()
    log.info(f"Final DB: {len(final_docs)} documents, {final_chunks} total chunks")

    store.close()

    if fail > 0:
        log.warning("Some documents failed. Check the log above for details.")
        sys.exit(1)
    else:
        log.info("All documents ingested successfully. DB is ready.")


if __name__ == "__main__":
    main()
