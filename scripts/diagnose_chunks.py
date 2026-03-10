"""Diagnostic: sample 10 random chunks from each document and show everything.

Usage:
    python scripts/diagnose_chunks.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

PROJECT_ROOT = Path(__file__).parent.parent


def main():
    from airrag.config import AirRAGConfig
    from airrag.store.knowledge_store import KnowledgeStore

    config_path = PROJECT_ROOT / "airrag.toml"
    config = AirRAGConfig.from_toml(config_path) if config_path.exists() else AirRAGConfig.default()

    # Resolve DB path
    knowledge_db_path = Path(config.storage.knowledge_db)
    if not knowledge_db_path.is_absolute():
        knowledge_db_path = PROJECT_ROOT / knowledge_db_path

    import lancedb

    store = KnowledgeStore(str(knowledge_db_path))
    store.connect(embedding_dim=1024)

    # Open LanceDB directly in case _chunks_table didn't auto-detect
    lance_dir = str(knowledge_db_path.parent / "lance_knowledge")
    lance_db = lancedb.connect(lance_dir)
    raw_tables = lance_db.list_tables() if hasattr(lance_db, 'list_tables') else lance_db.table_names()
    # list_tables() may return an object with .tables attribute instead of a plain list
    if hasattr(raw_tables, 'tables'):
        available_tables = raw_tables.tables
    else:
        available_tables = list(raw_tables)
    print(f"LanceDB tables found: {available_tables}")

    if "chunks" not in available_tables:
        print("ERROR: No 'chunks' table in LanceDB! Data may be missing.")
        return

    chunks_table = lance_db.open_table("chunks")

    docs = store.list_documents()
    if not docs:
        print("No documents in the database.")
        return

    print("=" * 100)
    print("CHUNK QUALITY DIAGNOSTIC")
    print("=" * 100)

    # Global stats
    total_chunks = chunks_table.count_rows()
    print(f"\nTotal documents: {len(docs)}")
    print(f"Total chunks: {total_chunks}")
    print()

    for doc in docs:
        print("=" * 100)
        print(f"DOCUMENT: {doc.filename}")
        print(f"  ID: {doc.id} | Pages: {doc.num_pages} | Chunks: {doc.num_chunks} | Size: {doc.size_bytes:,} bytes")
        print(f"  Chunks/Page ratio: {doc.num_chunks / max(doc.num_pages, 1):.2f}")
        print("=" * 100)

        # Get ALL chunks for this document to compute stats
        all_chunks = (
            chunks_table.search()
            .where(f"doc_id = {doc.id}")
            .select(["chunk_id", "doc_id", "text", "source", "char_offset",
                      "page_number", "chapter", "chunk_type", "collection"])
            .limit(100000)
            .to_list()
        )

        if not all_chunks:
            print("  NO CHUNKS FOUND IN LANCEDB!\n")
            continue

        # Compute size stats
        lengths = [len(c["text"]) for c in all_chunks]
        word_counts = [len(c["text"].split()) for c in all_chunks]
        types = {}
        pages_seen = set()
        empty_count = 0
        for c in all_chunks:
            t = c["chunk_type"]
            types[t] = types.get(t, 0) + 1
            if c["page_number"] is not None:
                pages_seen.add(c["page_number"])
            if len(c["text"].strip()) == 0:
                empty_count += 1

        print(f"\n  --- STATISTICS ---")
        print(f"  Chunk count: {len(all_chunks)}")
        print(f"  Chunk types: {types}")
        print(f"  Empty chunks: {empty_count}")
        print(f"  Pages covered: {len(pages_seen)} / {doc.num_pages} "
              f"({len(pages_seen) / max(doc.num_pages, 1) * 100:.1f}%)")
        if pages_seen:
            print(f"  Page range: {min(pages_seen)} - {max(pages_seen)}")

        print(f"\n  Character length:")
        print(f"    Min:    {min(lengths):,}")
        print(f"    Max:    {max(lengths):,}")
        print(f"    Mean:   {sum(lengths) / len(lengths):,.0f}")
        print(f"    Median: {sorted(lengths)[len(lengths) // 2]:,}")
        print(f"    Total:  {sum(lengths):,}")

        print(f"\n  Word count:")
        print(f"    Min:    {min(word_counts):,}")
        print(f"    Max:    {max(word_counts):,}")
        print(f"    Mean:   {sum(word_counts) / len(word_counts):,.0f}")
        print(f"    Median: {sorted(word_counts)[len(word_counts) // 2]:,}")
        print(f"    Total:  {sum(word_counts):,}")

        # Size distribution buckets
        buckets = {"<100 chars": 0, "100-500": 0, "500-1000": 0,
                    "1000-2000": 0, "2000-5000": 0, ">5000": 0}
        for l in lengths:
            if l < 100:
                buckets["<100 chars"] += 1
            elif l < 500:
                buckets["100-500"] += 1
            elif l < 1000:
                buckets["500-1000"] += 1
            elif l < 2000:
                buckets["1000-2000"] += 1
            elif l < 5000:
                buckets["2000-5000"] += 1
            else:
                buckets[">5000"] += 1

        print(f"\n  Size distribution:")
        for bucket, count in buckets.items():
            bar = "█" * int(count / max(len(all_chunks), 1) * 40)
            pct = count / len(all_chunks) * 100
            print(f"    {bucket:>12}: {count:4} ({pct:5.1f}%) {bar}")

        # Sample 10 random chunks
        sample = random.sample(all_chunks, min(10, len(all_chunks)))
        sample.sort(key=lambda c: c["chunk_id"])

        print(f"\n  --- 10 RANDOM CHUNKS ---\n")
        for i, c in enumerate(sample, 1):
            text = c["text"]
            char_len = len(text)
            word_len = len(text.split())

            # Show first 300 and last 100 chars for long chunks
            if char_len > 500:
                preview = text[:300] + f"\n    [...{char_len - 400} chars omitted...]\n    " + text[-100:]
            else:
                preview = text

            # Clean up for display
            preview = preview.replace("\n", "\n    ")

            print(f"  [{i}] chunk_id={c['chunk_id']} | page={c['page_number']} | "
                  f"type={c['chunk_type']} | chars={char_len:,} | words={word_len}")
            print(f"      source: {c['source']}")
            print(f"      chapter: {c['chapter'] or '(none)'}")
            print(f"      char_offset: {c['char_offset']}")
            print(f"    ----")
            print(f"    {preview}")
            print(f"    ----\n")

        print()

    store.close()
    print("Done.")


if __name__ == "__main__":
    random.seed(42)  # reproducible sampling
    main()
