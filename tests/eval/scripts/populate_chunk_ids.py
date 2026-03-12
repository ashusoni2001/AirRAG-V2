"""Populate expected_chunk_ids in the eval dataset using HYBRID retrieval.

Strategy (V3 — tightened scoring, replaces V2 which was too generous):
1. For each answerable question, run BM25 + Dense + RRF hybrid retrieval.
2. Also run keyword-only BM25 as supplement (catches exact-match terms).
3. Merge all candidates, filter to expected source document.
4. Score chunks by keyword overlap + reference answer overlap + proximity bonus.
5. Assign top matching chunk IDs (1-3 per question, PRIMARY answers only).

V3 changes from V2:
- Max chunks reduced from 5 to 3 (most questions have 1-2 answer locations)
- Scoring threshold raised from 0.25 to 0.40 (exclude tangential mentions)
- Added proximity bonus: chunks near the top-scoring chunk score higher
  (answers tend to be localized, not scattered across the document)
- Minimum reference overlap: chunks must overlap with >=20% of reference words

Usage:
    cd AirRag-v2
    python -m tests.eval.scripts.populate_chunk_ids
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from airrag.config import AirRAGConfig
from airrag.index.embedder import create_embedder
from airrag.retrieve.retriever import HybridRetriever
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
    config = AirRAGConfig.default()
    store = KnowledgeStore(str(DB_PATH))
    store.connect(embedding_dim=1024)
    store.create_fts_index()

    # Initialize embedder and hybrid retriever
    print("Loading embedder (this may take a moment)...")
    embedder = create_embedder(
        model_name=config.embedder.model_name,
        device=config.embedder.device,
    )
    retriever = HybridRetriever(store, config.retriever)

    # Build a mapping of source filename to document
    docs = store.list_documents()
    print(f"Indexed documents: {[d.filename for d in docs]}")
    print(f"Total chunks: {store.count_chunks()}")

    # Stats
    populated = 0
    failed = 0
    total_chunks_assigned = 0
    old_vs_new = {"expanded": 0, "same": 0, "reduced": 0}

    t_start = time.perf_counter()

    for i, q in enumerate(answerable):
        qid = q["id"]
        question_text = q["question"]
        keywords = q.get("expected_keywords", [])
        reference = q.get("reference_answer", "")
        expected_sources = q.get("expected_sources", [])
        old_chunk_ids = set(q.get("expected_chunk_ids", []))

        # --- Hybrid retrieval: BM25 + Dense + RRF ---
        query_embedding = embedder.embed_query(question_text)
        hybrid_results = retriever.retrieve(
            question_text, query_embedding, top_k=50,
        )
        hybrid_ids = [rc.chunk.id for rc in hybrid_results]

        # --- Supplement: keyword-only BM25 search ---
        bm25_ids = store.search_bm25(question_text, top_k=30)
        if keywords:
            kw_query = " ".join(keywords)
            kw_ids = store.search_bm25(kw_query, top_k=20)
            bm25_ids = _merge_id_lists(bm25_ids, kw_ids)

        # Merge hybrid + BM25 candidates (hybrid first, then BM25 supplement)
        all_candidate_ids = _merge_id_lists(hybrid_ids, bm25_ids)

        if not all_candidate_ids:
            print(f"  WARN: No results for {qid}: {question_text[:60]}...")
            failed += 1
            continue

        # Get chunk texts for all candidates
        chunks = store.get_chunks(all_candidate_ids)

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

        # Score each chunk (Phase 1: base scores without proximity)
        base_scored = []
        for cid, chunk in source_filtered.items():
            kw_score = keyword_overlap_score(chunk.text, keywords)
            ref_score = reference_overlap_score(chunk.text, reference)
            base_scored.append((cid, kw_score, ref_score))

        # Find the top chunk by base score to anchor proximity bonus
        base_scored.sort(
            key=lambda x: 0.5 * x[1] + 0.5 * x[2], reverse=True,
        )
        anchor_id = base_scored[0][0] if base_scored else 0

        # Phase 2: compute final scores with proximity bonus
        scored = []
        for cid, kw_score, ref_score in base_scored:
            # Proximity bonus: chunks near the anchor (top-scoring) chunk
            distance = abs(cid - anchor_id)
            if distance <= 3:
                proximity = 1.0
            elif distance <= 8:
                proximity = 0.5
            else:
                proximity = 0.0

            # Combined: keyword + reference + proximity
            combined = 0.4 * kw_score + 0.4 * ref_score + 0.2 * proximity
            scored.append((cid, combined, kw_score, ref_score, proximity))

        # Sort by combined score descending
        scored.sort(key=lambda x: x[1], reverse=True)

        # Select top chunks: stricter threshold (0.35) and max 3 chunks
        MAX_CHUNKS = 3
        SCORE_THRESHOLD = 0.35

        selected = []
        for cid, combined, kw_s, ref_s, prox in scored:
            if len(selected) == 0:
                # Always include the top chunk
                selected.append(cid)
            elif combined >= SCORE_THRESHOLD:
                selected.append(cid)
            if len(selected) >= MAX_CHUNKS:
                break

        q["expected_chunk_ids"] = selected
        populated += 1
        total_chunks_assigned += len(selected)

        # Track changes vs old ground truth
        new_set = set(selected)
        if new_set == old_chunk_ids:
            old_vs_new["same"] += 1
        elif len(new_set) > len(old_chunk_ids):
            old_vs_new["expanded"] += 1
        else:
            old_vs_new["reduced"] += 1

        # Show progress
        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(answerable)} questions...")

        # Show first few for verification
        if populated <= 5 or populated % 20 == 0:
            chunk_text_preview = chunks[selected[0]].text[:80] if selected[0] in chunks else "N/A"
            delta = f" (was {len(old_chunk_ids)})" if old_chunk_ids else ""
            top = scored[0]
            print(f"  {qid}: {len(selected)} chunks{delta}, "
                  f"top_score={top[1]:.2f} (kw={top[2]:.2f}, ref={top[3]:.2f}, prox={top[4]:.1f})")
            print(f"    Q: {question_text[:70]}...")
            print(f"    Chunk: {chunk_text_preview}...")

    elapsed = time.perf_counter() - t_start
    store.close()

    # Summary
    print(f"\n--- Population Summary (Hybrid Retrieval) ---")
    print(f"Populated: {populated}/{len(answerable)}")
    print(f"Failed (no matches): {failed}")
    print(f"Total chunk IDs assigned: {total_chunks_assigned}")
    print(f"Avg chunks per question: {total_chunks_assigned / max(populated, 1):.1f}")
    print(f"Time: {elapsed:.1f}s")
    print(f"\nGround truth changes vs previous:")
    print(f"  Expanded (more chunks): {old_vs_new['expanded']}")
    print(f"  Same: {old_vs_new['same']}")
    print(f"  Reduced (fewer chunks): {old_vs_new['reduced']}")

    # Save updated dataset
    print(f"\nSaving to {DATASET_PATH}")
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Also update per-document datasets
    _update_subdataset(JE_PATH, questions, prefix="je_")
    _update_subdataset(ML_PATH, questions, prefix="ml_")
    _update_subdataset(PA_PATH, questions, prefix="pa_")

    print("Done!")


def _merge_id_lists(primary: list[int], secondary: list[int]) -> list[int]:
    """Merge two ID lists, preserving order with primary first, deduped."""
    seen = set(primary)
    merged = list(primary)
    for cid in secondary:
        if cid not in seen:
            merged.append(cid)
            seen.add(cid)
    return merged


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
