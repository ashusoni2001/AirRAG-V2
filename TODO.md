# AirRAG-V2: Consolidated TODO

**Created:** 2026-03-13 | **Updated:** 2026-03-13
**Test suite:** 155/155 unit tests passing
**Completed fixes:** 37

---

## TIER 0 — CRITICAL (Ship-blocking) — ALL DONE

| # | Item | Status |
|---|------|--------|
| T0.1 | Add `.gitignore` | DONE |
| T0.2 | Rotate Anthropic API key | MANUAL — user must rotate in Anthropic dashboard |
| T0.3 | Wire `ctx.shutdown()` to FastAPI lifespan | DONE |
| T0.4 | Global exception handler on FastAPI app | DONE |
| T0.5 | `rerank_top_k` 15 → 30 | DONE |

---

## TIER 1 — HIGH — MOSTLY DONE

| # | Item | Status | Notes |
|---|------|--------|-------|
| T1.1 | Kill broken keyword stemmer, enable semantic expansion | SKIPPED | Stemmer is additive (low risk). Semantic default adds LLM dependency to every search — not worth the regression risk |
| T1.2 | Prepend chapter/source metadata to chunk text | DEFERRED | Requires reindex — batch with other reindex items |
| T1.3 | Add missing CRUD endpoints | DONE | `DELETE /documents/{id}`, `DELETE /memories/{id}` |
| T1.4 | Fix memory tool hardcoded `"default_user"` | DONE | Engine now injects `_user_id` into tool kwargs |
| T1.4b | Cross-session conversation history tool | DONE | `conversation_history` tool — searches turns across all sessions per user |
| T1.5 | Add input validation on API models | DONE | Literal enum on provider, min/max length on message, max_length on IDs |
| T1.6 | Pin dependency versions | DONE | All deps pinned with `~=` (compatible release) |
| T1.7 | Post-process Docling chunks to add overlap | DEFERRED | Requires reindex — batch with other reindex items |

---

## TIER 2 — MEDIUM

| # | Item | Status | Notes |
|---|------|--------|-------|
| T2.1 | Table-to-text descriptions at index time | TODO | Requires reindex + LLM calls during indexing |
| T2.2 | Dockerfile + docker-compose | TODO | Deployment config |
| T2.3 | Use bge-m3 sparse embeddings for BM25 | TODO | Major pipeline change |
| T2.4 | Fix semaphore TOCTOU race | DONE | Atomic acquire via `asyncio.wait_for` |
| T2.5 | Verify bge-m3 query instruction prefix | TODO | Needs testing with/without prefix |
| T2.6 | API integration tests | TODO | TestClient endpoint tests |
| T2.7 | Structured JSON logging | TODO | Replace print-style logging |
| T2.8 | `count_chunks_for_doc` perf fix | DONE | Now uses `count_rows(filter)` |
| T2.9 | Thread collection param through upload | DONE | Flows from endpoint → indexer → store |
| T2.10 | Remove dead `shutil` import | DONE | Cleaned up |

---

## TIER 3 — ARCHITECTURAL (Bigger lifts, major quality jumps)

| # | Item | Area | Effort | Notes |
|---|------|------|--------|-------|
| T3.1 | Contextual chunk enrichment at index time | Pipeline | 1 day | LLM-generated context per chunk. Requires reindex |
| T3.2 | Parent-child chunking | Pipeline | 1 day | Index small, retrieve parent |
| T3.3 | Query classification / routing | Pipeline | 4 hr | Route by query type |
| T3.4 | ColBERT-style late interaction | Pipeline | 1 day | bge-m3 token-level interactions |
| T3.5 | Adaptive/iterative retrieval | Pipeline | 4 hr | Refine query if scores low |
| T3.6 | Lost-in-the-middle mitigation | Pipeline | 1 hr | Reorder chunks best-first-and-last |

---

## TIER 4 — CONDITIONAL (Only if metrics still fail)

| # | Item | Notes |
|---|------|-------|
| T4.1 | HyDE | Only if Recall@5 still < 0.6 |
| T4.2 | MMR diversity reranking | Only if multi_chunk weak |
| T4.3 | Ground truth fix | Deferred per user request |
| T4.4 | rerank_top_k sweep with eval | After baseline run |

---

## Reindex Batching

These items all require re-indexing documents. Do them together:
- T1.2 (metadata in chunk text)
- T1.7 (Docling overlap)
- T2.1 (table-to-text)
- T2.5 (verify bge-m3 prefix)
- T3.1 (contextual enrichment — if doing Tier 3 same sprint)

---

## Metrics Targets (IMMUTABLE)

| Metric | Current (Post-GT Fix) | Target | Gap |
|--------|---------|--------|-----|
| MRR | 0.6517 | >= 0.5 | PASS |
| Recall@5 | 0.5000 | >= 0.6 | 0.10 gap |
| Hit@5 | 0.7946 | >= 0.85 | 0.06 gap |

## Known Issues

| Issue | Status | Notes |
|-------|--------|-------|
| Ollama pipeline broken | OPEN | Needs debugging — discovered 2026-03-13 |
| UI streaming | REVERTED | Generator approach caused display issues in Gradio 6.8.0 |
