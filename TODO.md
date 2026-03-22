# AirRAG-V2: Consolidated TODO

**Created:** 2026-03-13 | **Updated:** 2026-03-22
**Test suite:** 155/155 unit tests passing
**Completed fixes:** 50 (38 prior + 10 server/BGEM3 fixes + 2 new features)
**Codebase:** ~16,000 lines Python across 48 source files

---

## P0 — Immediate

| # | Item | Status |
|---|------|--------|
| P0.1 | Revoke Anthropic API key + `git rm --cached .env` | TODO — manual |
| P0.2 | Remove 97 `.pyc` files from git tracking | TODO |
| P0.3 | End-to-end test of BGEM3 pipeline (init → index → query → 3-stage retrieval) | **DONE** (Session 19-20) |

---

## P1 — Manual Format Testing

Test all newly supported formats end-to-end through the UI/API:

| # | Format Group | Formats | Status |
|---|-------------|---------|--------|
| P1.1 | Modern Office | DOCX, PPTX, XLSX | TODO |
| P1.2 | Legacy Office (LibreOffice) | DOC, PPT, XLS | TODO |
| P1.3 | OpenDocument (LibreOffice) | ODT, ODS, ODP | TODO |
| P1.4 | RTF (LibreOffice) | RTF | TODO |
| P1.5 | Web/Markup | HTML, CSV, MD | TODO |
| P1.6 | Images (OCR) | PNG, JPG | TODO |
| P1.7 | Structured | JSON, XML, TXT | TODO |
| P1.8 | Cross-format RAG query | Mixed results | TODO |

---

## P2 — BGEM3 Pipeline Validation & Eval

Pipeline code is BUILT (Session 18). Needs end-to-end validation and eval comparison.

| # | Item | Status |
|---|------|--------|
| P2.1 | Reindex existing docs with BGEM3 pipeline | **DONE** (re-indexed on H100 server) |
| P2.2 | Run eval: Base vs Full pipeline comparison | TODO |
| P2.3 | Unit tests for BGEM3 pipeline (4 new files, 0 test coverage) | TODO |

Batch with reindex items:
- T1.2 (metadata in chunk text)
- T2.1 (table-to-text descriptions)
- T2.5 (query instruction prefix verification)

---

## P3 — Security Hardening

| # | Item | Status |
|---|------|--------|
| P3.1 | WebSocket auth bypass (API key check) | TODO |
| P3.2 | WebSocket semaphore + message length validation | TODO |
| P3.3 | User authorization (session/memory ownership) | TODO |
| P3.4 | `chat_stream()` timeout | TODO |
| P3.5 | Ollama httpx client shutdown | TODO |
| P3.6 | LIKE query injection fix in conversation_history | TODO |

---

## P4 — Reliability Fixes

| # | Item | Status |
|---|------|--------|
| P4.1 | Parser VRAM cleanup between documents | TODO |
| P4.2 | Atomic indexing (rollback on partial failure) | TODO |
| P4.3 | SQLite `busy_timeout` | TODO |
| P4.4 | Background task tracking + shutdown cancellation | TODO |
| P4.5 | OOM retry escalation (embedder + reranker) | TODO |
| P4.6 | Cache TTL | TODO |
| P4.7 | Multi-statement transaction safety in state_store | TODO |

---

## P5 — Deployment Infrastructure

| # | Item | Status |
|---|------|--------|
| P5.1 | Delete `requirements.txt` (single source in pyproject.toml) | TODO |
| P5.2 | Generate lock file | TODO |
| P5.3 | Dockerfile + docker-compose | TODO |
| P5.4 | CI/CD pipeline | TODO |

---

## Conditional (Only if metrics warrant)

| # | Item | Trigger |
|---|------|---------|
| T4.1 | HyDE | Only if Recall@5 < 0.6 after bge-m3 Full pipeline eval |
| T4.2 | MMR diversity reranking | Only if multi_chunk weak |

---

## Architectural (Tier 3, after BGEM3 validated)

| # | Item | Area |
|---|------|------|
| T3.1 | Contextual chunk enrichment | Pipeline |
| T3.2 | Parent-child chunking | Pipeline |
| T3.3 | Query classification/routing | Pipeline |
| T3.5 | Adaptive/iterative retrieval | Pipeline |
| T3.6 | Lost-in-the-middle mitigation | Pipeline |

---

## Completed (Prior Tiers)

### Tier 0 — Critical (ALL DONE)
T0.1 .gitignore, T0.3 lifespan, T0.4 exception handler, T0.5 rerank_top_k 30

### Tier 1 — High (DONE except reindex items)
T1.3 CRUD endpoints, T1.4 user_id injection, T1.4b conversation_history tool,
T1.5 input validation, T1.6 pinned deps
- SKIPPED: T1.1 (stemmer low risk), DEFERRED: T1.2/T1.7 (require reindex)

### Tier 2 — Medium (Quick fixes DONE)
T2.4 semaphore TOCTOU, T2.8 count_chunks perf, T2.9 collection param, T2.10 dead import

### Session 17 Fixes
OLL.1 Ollama native /api/chat, OLL.2 asyncio.run() httpx corruption,
FMT.1 Docling format wiring (VTT, BMP/GIF/WebP), FMT.2 Audio/Video ASR,
FMT.3 Legacy Office via LibreOffice

### Session 18 — BGEM3 Full Capacity Pipeline (2026-03-14)
Built complete parallel pipeline (4 new files, 1,285 lines). Two rounds of self-critique.
10 real bugs found and fixed. 3 false positives identified and skipped.

---

## Metrics Targets (IMMUTABLE)

| Metric | Current (Post-GT Fix) | Target | Gap |
|--------|---------|--------|-----|
| MRR | 0.6517 | >= 0.5 | PASS |
| Recall@5 | 0.5000 | >= 0.6 | 0.10 gap |
| Hit@5 | 0.7946 | >= 0.85 | 0.06 gap |

---

## Known Limitations

| Issue | Status | Notes |
|-------|--------|-------|
| Ollama pipeline | FIXED | Switched to native `/api/chat` (Session 17) |
| UI streaming | REVERTED | Generator approach caused display issues in Gradio 6.8.0 |
| BGEM3 pipeline | **WORKING** | First E2E test passed (Session 19-20). 10 bugs found & fixed. |
| Direct RAG citations | PARTIAL | Citations appear but not fully clickable in Direct RAG mode |
| Pipeline switch VRAM | KNOWN | Switching Base↔Full mid-session wastes ~2GB VRAM (both embedders loaded). Restart to clear. |

### Session 19-20 Fixes (2026-03-21/22)

**Server deployment fixes:**
- UI init guards (get_doc_list, get_memory_info, get_session_list)
- FTS index rebuild on startup
- LanceDB zombie document cleanup

**BGEM3 pipeline fixes:**
- float16 JSON serialization (`json.dumps` on numpy float16)
- Dense ranking inverted (distance→similarity conversion)
- float16 ColBERT normalization precision loss
- Sparse index float16 inconsistency across restarts
- `delete_doc_chunks` pending chunks memory leak

**New features:**
- Ollama dynamic model selector (auto-detect from `/api/tags`)
- Direct RAG mode toggle (skip agent probe, ~2s TTFT)
- Semantic expansion toggle (disable LLM query rewriting)
