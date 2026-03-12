# AirRAG-V2: Bug Fix & Task Tracker

**Last updated:** 2026-03-12
**Test suite:** 155/155 unit tests passing

---

## Completed Fixes (27 total)

| # | Bug/Feature | File(s) | Severity | Status |
|---|-------------|---------|----------|--------|
| 0.1 | History filter bug (fragile object equality) | `engine.py:136,262` | Critical | DONE |
| 0.2 | Anthropic streaming drops tool_result/tool_use formatting | `client.py:330-366` | Critical | DONE |
| 0.4 | Local streaming buffers entire response (list() consumes generator) | `client.py:615-656` | Critical | DONE |
| 0.5 | UI eval judge_resp undefined + brittle JSON parsing | `ui/app.py:346-388` | Critical | DONE |
| 1.1 | LanceDB filter injection (f-string in .where/.delete) | `knowledge_store.py` | High | DONE |
| 1.2 | Rank gaps when chunks missing from chunk_map | `retriever.py:51`, `reranker.py` | High | DONE |
| 1.3 | Embedder GPU thread safety (ThreadPoolExecutor concurrency) | `embedder.py` | High | DONE |
| 1.4 | drop_all() fails (un-normalized list_tables result) | `knowledge_store.py` | High | DONE |
| 1.6 | File upload: no extension/size/param validation | `server.py:211-271` | High | DONE |
| 1.7 | WebSocket: no idle timeout, no explicit close on error | `server.py:145-205` | High | DONE |
| 1.8 | Ollama: no connection check before client creation | `client.py:396-421` | High | DONE |
| 1.9 | Memory extraction race: _turns_since_extraction unprotected | `memory.py:68-70,122-129` | High | DONE |
| 2.4a | analyze_data: collection param accepted but never passed | `analyze.py:38` | Medium | DONE |
| 2.4b | rag_search: collection param missing from tool entirely | `rag_search.py:105-131` | Medium | DONE |
| 2.8 | CORS: allow_origins=["*"] with allow_credentials=True | `server.py:40-52` | Medium | DONE |
| 3.2 | Reranker score calibration (sigmoid normalization) | `reranker.py` | Medium | DONE |
| 3.3 | Double LLM call in streaming (probe + stream = 2x cost) | `engine.py:281-322` | High | DONE |
| 4.1 | Semantic query expansion (LLM-based rewriting) | NEW: `semantic_expander.py` | Feature | DONE |
| 5.2a | LLM request timeout (configurable, default 120s) | `client.py`, `config.py` | High | DONE |
| 5.2b | LLM retry with exponential backoff (rate limit, 5xx) | `client.py` | High | DONE |
| 5.2c | GPU OOM handling (clear cache + retry with smaller batch) | `reranker.py`, `embedder.py` | Medium | DONE |
| 5.1 | API key authentication (optional, env-based) | `server.py` | Medium | DONE |
| 5.3a | Request ID tracing middleware | `server.py` | Medium | DONE |
| 5.3c | Enhanced health check (DB, GPU, model status) | `server.py` | Medium | DONE |
| 5.4b | Concurrent request limiting (semaphore) | `server.py` | Medium | DONE |
| 5.4c | Session cleanup (old session + turn deletion) | `state_store.py`, `server.py` | Medium | DONE |
| 5.4d | delete_session was orphaning turns (fixed) | `state_store.py` | Medium | DONE |
| 5.5 | Config validation on startup | `config.py`, `app.py` | Medium | DONE |

---

## Skipped (Audit False Positives — 7)

| # | Claimed Bug | Why Skipped |
|---|------------|-------------|
| 0.3 | Citation index mismatch | Citations always created/accessed from same list in same call |
| 1.5 | Reflection loop loses tool calls | `response.tool_calls` guaranteed empty in the else branch |
| 2.1 | Token budget ignores memories | Memories appended to system_text BEFORE budget calc (line 67 before 72) |
| 2.3 | Memory extraction missing system role | Extraction prompt is self-contained, no system message needed |
| 2.5 | Ollama tool calling no fallback | Ollama API gracefully ignores unsupported tools param |
| 2.7 | count_chunks double query | Uses `count_rows()` — single efficient call |
| FTS | FTS rebuild per document (O(n^2)) | Already fixed — index_directory passes rebuild_fts=False, rebuilds once |

---

## Remaining Application Items

### Production Hardening (Phase 5)
| # | Item | Status | Notes |
|---|------|--------|-------|
| 5.1 | API authentication | DONE | Optional via AIRRAG_API_KEY env var |
| 5.2 | Error handling (timeout, retry, OOM) | DONE | All three sub-items complete |
| 5.3a | Request tracing middleware | DONE | X-Request-ID + timing |
| 5.3b | Structured JSON logging | TODO | Replace print-style logging |
| 5.3c | Enhanced health check | DONE | DB, GPU, model status |
| 5.4 | SQLite thread safety | ALREADY DONE | WAL + write locks on both stores |
| 5.4b | Concurrent request limiting | DONE | Semaphore, configurable via env |
| 5.4c | Session expiry and cleanup | DONE | cleanup_old_sessions + API endpoint |
| 5.5 | Config validation | DONE | Validates on startup |

### Pipeline Tuning (Phase 3) — needs eval runs
| # | Item | Status | Notes |
|---|------|--------|-------|
| 3.1 | rerank_top_k sweep (20/25/30) | TODO | Needs eval baseline run |
| 3.3 | Adjacent chunk expansion | CONDITIONAL | Needs GT audit to decide |
| 3.4 | Combined evaluation | TODO | After 3.1 |

### Advanced RAG (Phase 4)
| # | Item | Status | Notes |
|---|------|--------|-------|
| 4.1 | Semantic query expansion | DONE | Set mode="semantic" or "both" in config |
| 4.2 | HyDE (Hypothetical Document Embeddings) | CONDITIONAL | Only if Recall@5 < 0.6 after other fixes |
| 4.3 | MMR diversity reranking | CONDITIONAL | Only if multi_chunk category remains weak |

### Eval Infrastructure (Phase 0) — ALREADY BUILT
| # | Item | Status |
|---|------|--------|
| 0.1 | A/B comparison tool | DONE (compare_reports.py) |
| 0.2 | Parameterized eval script | DONE (run_baseline.py --rerank_top_k etc.) |
| 0.3 | Fix eval runner to match production | DONE (rerank_top_k param) |
| 0.4 | Corrected baseline | TODO (needs eval run) |

### Ground Truth Fix (Phase 1) — DEFERRED per user request
| # | Item | Status |
|---|------|--------|
| 1.1-1.5 | GT audit + tighten + repopulate + rebaseline | DEFERRED |

---

## Remaining Tier 2 (Low Priority)

| # | Bug | Notes |
|---|-----|-------|
| 2.2 | Token count uses cl100k_base regardless of model | Minor — over-estimating is safe |
| 2.6 | Reranker batch: no error handling on partial batch failure | Now handled by OOM retry |
| 2.9 | Eval results not thread-safe | Eval-only, not production code |
| 2.10 | Eval path traversal | Eval-only, not production code |

---

## Current Metrics (Baseline 2026-03-11)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| MRR | 0.7395 | >= 0.5 | PASS |
| Recall@5 | 0.3775 | >= 0.6 | **FAIL** |
| Hit@5 | 0.8571 | >= 0.85 | PASS |
