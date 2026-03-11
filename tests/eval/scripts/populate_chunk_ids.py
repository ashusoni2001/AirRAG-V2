"""Populate expected_chunk_ids in the eval dataset.

Strategy:
1. For each answerable question, run BM25 search against the live index.
2. Filter results to chunks from the expected source document.
3. Score chunks by keyword overlap with expected_keywords.
4. Assign top matching chunk IDs (1-3 per question).

This is a one-time script. Run it after indexing and before running evals.

Usage:
    cd AirRag-v2
    python -m tests.eval.scripts.populate_chunk_ids
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from airrag.store.knowledge_store import KnowledgeStore


DATASET_PATH = Path(__file__).resolve().parents[1] / "datasets" / "questions.json"
DB_PATH = Path(__file__).resolve().parents[3] / "data" / "knowledge.db"

# Also update per-document datasets
JE_PATH = Path(__file__).resolve().parents[1] / "datasets" / "jane_eyre_questions.json"
ML_PATH = Path(__file__).resolve().parents[1] / "datasets" / "ml_book_questions.json"
PA_PATH = Path(__file__).resolve().parents[1] / "datasets" / "testing_questions.json"


def keyword_overlap_score(text: str, keywords: list[str]) -> float:
    """Score a chunk by how many expected keywords it contains."""
    if not keywords:
        return 0.0
    text_lower = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in text_lower)
    return hits / len(keywords)


def reference_overlap_score(text: str, reference_answer: str) -> float:
    """Score by how many reference answer words appear in the chunk."""
    if not reference_answer:
        return 0.0
    # Use significant words (length > 3) from the reference answer
    ref_words = {w.lower() for w in reference_answer.split() if len(w) > 3}
    if not ref_words:
        return 0.0
    text_lower = text.lower()
    hits = sum(1 for w in ref_words if w in text_lower)
    return hits / len(ref_words)


def populate():
    print(f"Loading dataset from {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]
    answerable = [q for q in questions if q.get("is_answerable", True)]
    print(f"Total questions: {len(questions)}, Answerable: {len(answerable)}")

    # Connect to knowledge store
    print(f"Connecting to knowledge store at {DB_PATH}")
    store = KnowledgeStore(str(DB_PATH))
    store.connect(embedding_dim=1024)
    store.create_fts_index()

    # Build a mapping of source filename to document
    docs = store.list_documents()
    doc_map = {d.filename: d for d in docs}
    print(f"Indexed documents: {[d.filename for d in docs]}")

    # Stats
    populated = 0
    failed = 0
    total_chunks_assigned = 0

    for q in answerable:
        qid = q["id"]
        question_text = q["question"]
        keywords = q.get("expected_keywords", [])
        reference = q.get("reference_answer", "")
        expected_sources = q.get("expected_sources", [])

        # Search using BM25
        bm25_ids = store.search_bm25(question_text, top_k=30)

        # Also search using keywords joined as query
        if keywords:
            kw_query = " ".join(keywords)
            kw_ids = store.search_bm25(kw_query, top_k=20)
            # Merge, preserving order (BM25 first, then keyword-based)
            seen = set(bm25_ids)
            for cid in kw_ids:
                if cid not in seen:
                    bm25_ids.append(cid)
                    seen.add(cid)

        if not bm25_ids:
            print(f"  WARN: No BM25 results for {qid}: {question_text[:60]}...")
            failed += 1
            continue

        # Get chunk texts
        chunks = store.get_chunks(bm25_ids)

        # Filter to expected sources
        if expected_sources:
            source_filtered = {
                cid: chunk for cid, chunk in chunks.items()
                if chunk.source in expected_sources
            }
        else:
            source_filtered = chunks

        if not source_filtered:
            print(f"  WARN: No source-matched chunks for {qid}")
            failed += 1
            continue

        # Score each chunk
        scored = []
        for cid, chunk in source_filtered.items():
            kw_score = keyword_overlap_score(chunk.text, keywords)
            ref_score = reference_overlap_score(chunk.text, reference)
            # Combined score: keyword overlap weighted higher
            combined = 0.6 * kw_score + 0.4 * ref_score
            scored.append((cid, combined, kw_score, ref_score))

        # Sort by combined score descending
        scored.sort(key=lambda x: x[1], reverse=True)

        # Select top chunks: take all with combined > 0.3, or at least the top 1
        # Cap at 3 chunks per question
        selected = []
        for cid, combined, kw_s, ref_s in scored:
            if combined >= 0.3 or len(selected) == 0:
                selected.append(cid)
            if len(selected) >= 3:
                break

        q["expected_chunk_ids"] = selected
        populated += 1
        total_chunks_assigned += len(selected)

        # Show first few for verification
        if populated <= 5 or populated % 10 == 0:
            chunk_text_preview = chunks[selected[0]].text[:80] if selected[0] in chunks else "N/A"
            print(f"  {qid}: {len(selected)} chunks, top_score={scored[0][1]:.2f}")
            print(f"    Q: {question_text[:70]}...")
            print(f"    Chunk: {chunk_text_preview}...")

    store.close()

    # Summary
    print(f"\n--- Population Summary ---")
    print(f"Populated: {populated}/{len(answerable)}")
    print(f"Failed (no matches): {failed}")
    print(f"Total chunk IDs assigned: {total_chunks_assigned}")
    print(f"Avg chunks per question: {total_chunks_assigned / max(populated, 1):.1f}")

    # Save updated dataset
    print(f"\nSaving to {DATASET_PATH}")
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Also update per-document datasets
    _update_subdataset(JE_PATH, questions, prefix="je_")
    _update_subdataset(ML_PATH, questions, prefix="ml_")
    _update_subdataset(PA_PATH, questions, prefix="pa_")

    print("Done!")


def _update_subdataset(path: Path, all_questions: list, prefix: str):
    """Update a per-document dataset with chunk IDs from the combined dataset."""
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        sub_data = json.load(f)

    # Build lookup from combined
    lookup = {q["id"]: q["expected_chunk_ids"] for q in all_questions}

    updated = 0
    for q in sub_data["questions"]:
        if q["id"] in lookup:
            q["expected_chunk_ids"] = lookup[q["id"]]
            updated += 1

    with open(path, "w", encoding="utf-8") as f:
        json.dump(sub_data, f, indent=2, ensure_ascii=False)
    print(f"  Updated {path.name}: {updated} questions")


if __name__ == "__main__":
    populate()
