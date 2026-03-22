# AirRAG-V2: Bug Fix & Task Tracker

**Last updated:** 2026-03-22
**Test suite:** 155/155 unit tests passing

---

## Completed Fixes (50 total + 2 features + Session 18 BGEM3 + Session 19-20)

### Session 12 — Architecture Audit (2026-03-11)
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
| 1.6 | File upload: no extension/size/param validation | `server.py` | High | DONE |
| 1.7 | WebSocket: no idle timeout, no explicit close on error | `server.py` | High | DONE |
| 1.8 | Ollama: no connection check before client creation | `client.py` | High | DONE |
| 1.9 | Memory extraction race: _turns_since_extraction unprotected | `memory.py` | High | DONE |
| 2.4a | analyze_data: collection param accepted but never passed | `analyze.py` | Medium | DONE |
| 2.4b | rag_search: collection param missing from tool entirely | `rag_search.py` | Medium | DONE |
| 2.8 | CORS: allow_origins=["*"] with allow_credentials=True | `server.py` | Medium | DONE |
| 3.2 | Reranker score calibration (sigmoid normalization) | `reranker.py` | Medium | DONE |
| 3.3 | Double LLM call in streaming (probe + stream = 2x cost) | `engine.py` | High | DONE |

### Session 14 — Advanced RAG + Production (2026-03-12)
| # | Bug/Feature | File(s) | Severity | Status |
|---|-------------|---------|----------|--------|
| 4.1 | Semantic query expansion (LLM-based rewriting) | NEW: `semantic_expander.py` | Feature | DONE |
| 5.1 | API key authentication (optional, env-based) | `server.py` | Medium | DONE |
| 5.2a | LLM request timeout (configurable, default 120s) | `client.py`, `config.py` | High | DONE |
| 5.2b | LLM retry with exponential backoff (rate limit, 5xx) | `client.py` | High | DONE |
| 5.2c | GPU OOM handling (clear cache + retry with smaller batch) | `reranker.py`, `embedder.py` | Medium | DONE |
| 5.3a | Request ID tracing middleware | `server.py` | Medium | DONE |
| 5.3c | Enhanced health check (DB, GPU, model status) | `server.py` | Medium | DONE |
| 5.4b | Concurrent request limiting (semaphore) | `server.py` | Medium | DONE |
| 5.4c | Session cleanup (old session + turn deletion) | `state_store.py`, `server.py` | Medium | DONE |
| 5.4d | delete_session was orphaning turns (fixed) | `state_store.py` | Medium | DONE |
| 5.5 | Config validation on startup | `config.py`, `app.py` | Medium | DONE |

### Session 15 — Tier 0-2 Fixes (2026-03-13)
| # | Bug/Feature | File(s) | Severity | Status |
|---|-------------|---------|----------|--------|
| T0.1 | `.gitignore` added | `.gitignore` | Critical | DONE |
| T0.3 | FastAPI lifespan → `ctx.shutdown()` | `server.py` | Critical | DONE |
| T0.4 | Global exception handler (no traceback leaks) | `server.py` | Critical | DONE |
| T0.5 | `rerank_top_k` 15 → 30 | `config.py` | Critical | DONE |
| T1.3 | CRUD endpoints (DELETE /documents/{id}, DELETE /memories/{id}) | `server.py` | High | DONE |
| T1.4 | Memory tool uses actual user_id from request | `engine.py`, `memory_recall.py` | High | DONE |
| T1.5 | Input validation (Literal enum, min/max length) | `models.py` | High | DONE |
| T1.6 | Dependencies pinned with `~=` (compatible release) | `pyproject.toml` | High | DONE |
| T2.4 | Semaphore TOCTOU race fixed (atomic acquire) | `server.py` | Medium | DONE |
| T2.8 | `count_chunks_for_doc` uses `count_rows(filter)` | `knowledge_store.py` | Medium | DONE |
| T2.9 | Collection param threaded through upload → indexer → store | `server.py`, `indexer.py` | Medium | DONE |
| T2.10 | Dead `shutil` import removed | `server.py` | Medium | DONE |

### Session 16 — Cross-Session History + UI (2026-03-13)
| # | Bug/Feature | File(s) | Severity | Status |
|---|-------------|---------|----------|--------|
| T1.4b | Cross-session conversation history tool | NEW: `conversation_history.py`, `state_store.py`, `engine.py`, `context.py`, `app.py` | Feature | DONE |
| UI.1 | Chatbot copy button (`buttons=["copy"]`) | `ui/app.py` | UI | DONE |
| UI.2 | Streaming chat handler | `ui/app.py` | UI | REVERTED — caused display issues in Gradio 6.8.0 |

### Session 17 — Ollama Fix + Format Expansion (2026-03-13)
| # | Bug/Feature | File(s) | Severity | Status |
|---|-------------|---------|----------|--------|
| OLL.1 | Ollama pipeline: switched to native `/api/chat` | `client.py` | Critical | DONE |
| OLL.2 | `asyncio.run()` in rag_search corrupting httpx client | `rag_search.py`, `analyze.py` | Critical | DONE |
| FMT.1 | Wired up Docling's unused formats (VTT, BMP/GIF/WebP) | `docling_parser.py`, `server.py`, `indexer.py`, `ui/app.py` | Feature | DONE |
| FMT.2 | Audio/Video support via Docling ASR pipeline | `docling_parser.py`, `parser.py`, all extension lists | Feature | DONE (needs `docling[asr]` + ffmpeg) |
| FMT.3 | Legacy Office support via LibreOffice conversion | `parser.py`, all extension lists | Feature | DONE (LibreOffice found on system) |

### Session 18 — BGEM3 Full Capacity Pipeline (2026-03-14)

**New files created (separate flow, zero touch on existing pipeline):**

| # | File | Lines | Purpose | Status |
|---|------|-------|---------|--------|
| M3.1 | `src/airrag/index/bgem3_embedder.py` | 213 | FlagEmbedding wrapper: dense + sparse + ColBERT 128d | DONE |
| M3.2 | `src/airrag/store/bgem3_store.py` | 566 | LanceDB `chunks_m3` table + sparse inverted index + ColBERT blobs | DONE |
| M3.3 | `src/airrag/retrieve/bgem3_retriever.py` | 223 | Three-stage funnel: Dense+Sparse RRF → ColBERT MaxSim → CrossEncoder | DONE |
| M3.4 | `src/airrag/tools/bgem3_rag_search.py` | 283 | Pipeline wiring + query expansion + analyze tool | DONE |

**Existing files modified (additive only):**

| # | File | Change | Status |
|---|------|--------|--------|
| M3.5 | `config.py` | Added `BGEM3Config` + `BGEM3StagesConfig`, TOML loading, validation | DONE |
| M3.6 | `app.py` | Added `_init_bgem3_pipeline()`, conditional pipeline, bgem3 shutdown | DONE |
| M3.7 | `ui/app.py` | Pipeline radio button, `_index_bgem3()` helper, wired to init | DONE |

**Self-critique bugs found and fixed:**

| # | Bug | Fix | Real? |
|---|-----|-----|-------|
| SC.1 | UI switch had no effect (config overwritten by initialize) | `initialize()` skips TOML reload when config already set | YES |
| SC.2 | Double document parsing in `_index_bgem3` | Reads chunks from base store instead of re-parsing | YES |
| SC.3 | Two bge-m3 models loaded on GPU simultaneously | Base embedder loads on CPU when bgem3 enabled | YES |
| SC.4 | O(n) chunk ID generation per insert | In-memory counter initialized once on connect | YES |
| SC.5 | O(n) collection filter per sparse query | Cache with invalidation on delete | YES (premature but correct) |
| SC.6 | No query expansion in BGEM3 pipeline | Added KeywordQueryExpander + multi-variant retrieval | YES |
| SC.7 | `crossencoder_top_k` config was dead code | Pipeline now reads from `config.bgem3.stages.crossencoder_top_k` | YES |
| SC.8 | No cleanup on partial BGEM3 indexing failure | try/except with `store.delete_doc_chunks()` | YES |
| SC.9 | Dead code in retriever (`score_map`, `query_text_debug`) | Removed | NO (cosmetic) |
| SC.10 | ColBERT rerank skip check removed (wrong fix) | Reverted to original `colbert_top_k < len(candidates)` | FIX WAS WRONG |
| SC.11 | Double normalization in MaxSim | Removed redundant norm, cast to float32 | NO (negligible) |
| SC.12 | Truncation comment factually wrong | Corrected: dimensions are NOT variance-ordered | YES (comment) |
| SC.13 | analyze_data searched wrong store when bgem3 enabled | Created `create_bgem3_analyze_tool` using BGEM3 pipeline | YES |
| SC.14 | Collection dropped in `_index_bgem3` | Added `collection` to SELECT, passed to `insert_chunks` | YES |

### Session 19-20 — Server Deployment + BGEM3 E2E + Features (2026-03-21/22)

**Server deployment fixes:**

| # | Bug | File(s) | Severity | Status |
|---|-----|---------|----------|--------|
| S19.1 | UI crash: `AssertionError: Call connect() first` on page load | `ui/app.py` | Critical | DONE |
| S19.2 | FTS index not rebuilt at startup (BM25 silently empty) | `knowledge_store.py` | High | DONE |
| S19.3 | LanceDB vectors missing after data transfer (20/23 docs) | Diagnostic + cleanup | High | DONE |
| S19.4 | FlashRank fallback score scale mismatch (0 results) | Model download fix | High | DONE |

**BGEM3 pipeline bugs (found during first E2E run):**

| # | Bug | File(s) | Severity | Status |
|---|-----|---------|----------|--------|
| S19.5 | float16 JSON serialization (`json.dumps` on numpy float16) | `bgem3_store.py:293` | Critical | DONE |
| S19.6 | Dense ranking inverted (cosine distance used as score) | `bgem3_store.py:351` | Critical | DONE |
| S19.7 | float16 ColBERT normalization underflow | `bgem3_embedder.py:195-198` | High | DONE |
| S19.8 | Sparse weights stored as np.float16 (inconsistent after restart) | `bgem3_store.py:315` | High | DONE |
| S19.9 | `delete_doc_chunks` leaks `_pending_chunks` memory | `bgem3_store.py:455` | High | DONE |
| S19.10 | Direct RAG no retry on Anthropic overload | `ui/app.py` | Medium | DONE |

**New features:**

| # | Feature | File(s) | Status |
|---|---------|---------|--------|
| F19.1 | Ollama dynamic model selector (auto-detect from `/api/tags`) | `ui/app.py` | DONE |
| F19.2 | Direct RAG mode toggle (skip agent probe, ~2s TTFT) | `ui/app.py` | DONE |
| F19.3 | Semantic expansion toggle (disable query rewriting) | `ui/app.py` | DONE |

---

## Skipped (Audit False Positives — 7)

| # | Claimed Bug | Why Skipped |
|---|------------|-------------|
| 0.3 | Citation index mismatch | Citations always created/accessed from same list in same call |
| 1.5 | Reflection loop loses tool calls | `response.tool_calls` guaranteed empty in the else branch |
| 2.1 | Token budget ignores memories | Memories appended to system_text BEFORE budget calc |
| 2.3 | Memory extraction missing system role | Extraction prompt is self-contained |
| 2.5 | Ollama tool calling no fallback | Ollama API gracefully ignores unsupported tools param |
| 2.7 | count_chunks double query | Uses `count_rows()` — single efficient call |
| FTS | FTS rebuild per document (O(n²)) | Already fixed — index_directory passes rebuild_fts=False |

## Intentionally Skipped (Low Risk / Unnecessary)

| # | Item | Why Skipped |
|---|------|-------------|
| T1.1 | Kill keyword stemmer / semantic default | Stemmer is additive (low risk). Semantic default adds LLM dependency to every search |

---

## Remaining Work (Prioritized)

See `TODO.md` for the full prioritized list.

---

## Metrics Targets (IMMUTABLE)

| Metric | Current (Post-GT Fix) | Target | Gap |
|--------|---------|--------|-----|
| MRR | 0.6517 | >= 0.5 | PASS |
| Recall@5 | 0.5000 | >= 0.6 | 0.10 gap |
| Hit@5 | 0.7946 | >= 0.85 | 0.06 gap |
