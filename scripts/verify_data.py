"""Verify indexed data integrity — run after ingestion to catch issues BEFORE querying.

Usage:
    python scripts/verify_data.py
    python scripts/verify_data.py --query "keyboard split"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from airrag.config import AirRAGConfig
from airrag.store.knowledge_store import KnowledgeStore


def main():
    parser = argparse.ArgumentParser(description="Verify AirRAG indexed data integrity")
    parser.add_argument("--query", type=str, help="Optional: test a search query")
    args = parser.parse_args()

    config_path = Path(__file__).parent.parent / "airrag.toml"
    config = AirRAGConfig.from_toml(config_path) if config_path.exists() else AirRAGConfig.default()

    db_path = config.storage.knowledge_db
    if not Path(db_path).exists():
        print("FAIL: Database does not exist at", db_path)
        print("      Run ingestion first: python scripts/ingest.py")
        sys.exit(1)

    store = KnowledgeStore(db_path)
    store.connect(embedding_dim=1024)

    errors = []
    warnings = []

    # 1. Check documents
    docs = store.list_documents()
    print(f"\n{'='*60}")
    print(f"DATA INTEGRITY CHECK")
    print(f"{'='*60}")
    print(f"\nDocuments: {len(docs)}")

    if not docs:
        errors.append("No documents indexed")
    else:
        for d in docs:
            status = "OK" if d.num_chunks > 0 else "ZOMBIE (0 chunks!)"
            print(f"  [{status}] {d.filename} — {d.num_pages} pages, {d.num_chunks} chunks, {d.size_bytes:,} bytes")
            if d.num_chunks == 0:
                errors.append(f"Document '{d.filename}' has 0 chunks — zombie record, re-ingest needed")

    # 2. Check chunks in LanceDB
    chunk_count = store.count_chunks()
    print(f"\nChunks in LanceDB: {chunk_count}")

    total_doc_chunks = sum(d.num_chunks for d in docs)
    if chunk_count == 0 and total_doc_chunks > 0:
        errors.append(f"SQLite says {total_doc_chunks} chunks but LanceDB has 0 — data lost!")
    elif chunk_count != total_doc_chunks:
        warnings.append(f"Chunk count mismatch: SQLite={total_doc_chunks}, LanceDB={chunk_count}")

    # 3. Check FTS index
    print(f"\nFTS (BM25) index:", end=" ")
    try:
        fts_exists = store.conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()[0]
        if fts_exists:
            fts_count = store.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            print(f"OK ({fts_count} entries)")
            if fts_count == 0 and chunk_count > 0:
                errors.append("FTS index exists but is empty — BM25 search will return nothing")
        else:
            if chunk_count > 0:
                errors.append("FTS index missing — BM25 search will not work")
                print("MISSING")
            else:
                print("N/A (no chunks)")
    except Exception as e:
        warnings.append(f"Could not check FTS: {e}")
        print(f"ERROR ({e})")

    # 4. Sample chunk content
    if chunk_count > 0:
        print(f"\nSample chunks (first 3):")
        sample_ids = store.conn.execute("SELECT id FROM chunks LIMIT 3").fetchall()
        for (cid,) in sample_ids:
            chunk = store.get_chunk(cid)
            if chunk:
                preview = chunk.text[:120].replace("\n", " ")
                print(f"  [id={cid}] {preview}...")
            else:
                errors.append(f"Chunk id={cid} in SQLite but not retrievable")

    # 5. Test search if requested
    if args.query and chunk_count > 0:
        print(f"\n{'='*60}")
        print(f"SEARCH TEST: '{args.query}'")
        print(f"{'='*60}")

        # BM25
        bm25_results = store.search_bm25(args.query, top_k=3)
        print(f"\nBM25 results: {len(bm25_results)}")
        for cid, score in bm25_results[:3]:
            chunk = store.get_chunk(cid)
            if chunk:
                preview = chunk.text[:100].replace("\n", " ")
                print(f"  [score={score:.3f}] {preview}...")

        # Dense
        from airrag.index.embedder import create_embedder
        embedder = create_embedder(model_name=config.embedder.model_name, device=config.embedder.device)
        query_vec = embedder.embed_query(args.query)
        dense_results = store.search_dense(query_vec, top_k=3)
        print(f"\nDense (vector) results: {len(dense_results)}")
        for cid, dist in dense_results[:3]:
            chunk = store.get_chunk(cid)
            if chunk:
                preview = chunk.text[:100].replace("\n", " ")
                print(f"  [dist={dist:.3f}] {preview}...")

        if not bm25_results and not dense_results:
            errors.append(f"Search returned 0 results for '{args.query}' — retrieval is broken")

    # 6. Summary
    print(f"\n{'='*60}")
    if errors:
        print(f"RESULT: FAIL — {len(errors)} error(s)")
        for e in errors:
            print(f"  ERROR: {e}")
    elif warnings:
        print(f"RESULT: WARN — {len(warnings)} warning(s)")
        for w in warnings:
            print(f"  WARN: {w}")
    else:
        print(f"RESULT: ALL OK")
    print(f"{'='*60}\n")

    store.close()
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
