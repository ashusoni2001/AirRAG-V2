# AirRAG-V2: Bug Fix & Task Tracker

**Last updated:** 2026-03-13
**Test suite:** 155/155 unit tests passing

---

## Completed Fixes (38 total + 2 features)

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

### Session 17 — Ollama Fix + Format Expansion + Production Audit (2026-03-13)
| # | Bug/Feature | File(s) | Severity | Status |
|---|-------------|---------|----------|--------|
| OLL.1 | Ollama pipeline: switched to native `/api/chat` | `client.py` | Critical | DONE |
| OLL.2 | `asyncio.run()` in rag_search corrupting httpx client | `rag_search.py`, `analyze.py` | Critical | DONE |
| FMT.1 | Wired up Docling's unused formats (VTT, BMP/GIF/WebP) | `docling_parser.py`, `server.py`, `indexer.py`, `ui/app.py` | Feature | DONE |
| FMT.2 | Audio/Video support via Docling ASR pipeline | `docling_parser.py`, `parser.py`, all extension lists | Feature | DONE (needs `docling[asr]` + ffmpeg) |
| FMT.3 | Legacy Office support via LibreOffice conversion | `parser.py`, all extension lists | Feature | DONE (LibreOffice found on system) |

---

## Open Issues

*None from previous sessions — all resolved.*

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

### P0 — Immediate (10 min)
- [ ] Revoke Anthropic API key + `git rm --cached .env`
- [ ] Remove 97 `.pyc` files from git tracking

### P1 — Manual Format Testing
Test all newly supported formats end-to-end through the UI/API:
- [ ] Modern Office: DOCX, PPTX, XLSX
- [ ] Legacy Office: DOC, PPT, XLS (via LibreOffice)
- [ ] OpenDocument: ODT, ODS, ODP (via LibreOffice)
- [ ] RTF (via LibreOffice)
- [ ] Web/Markup: HTML, CSV, MD
- [ ] Images: PNG, JPG (OCR)
- [ ] Structured: JSON, XML, TXT
- [ ] Cross-format RAG query

### P2 — bge-m3 Full Capacity (Dense + Sparse + ColBERT)
Switch from sentence-transformers to FlagEmbedding. Store all 3 representations.
Config/UI switch for retrieval mode. Requires reindex.
Batch with: T1.2 (metadata in chunks), T2.1 (table-to-text), T2.5 (query prefix).

### P3 — Security Hardening
- [ ] WebSocket auth bypass (API key check)
- [ ] WebSocket semaphore + message length validation
- [ ] User authorization (session/memory ownership)
- [ ] `chat_stream()` timeout
- [ ] Ollama httpx client shutdown
- [ ] LIKE query injection fix in conversation_history

### P4 — Reliability Fixes
- [ ] Parser VRAM cleanup between documents
- [ ] Atomic indexing (rollback on partial failure)
- [ ] SQLite `busy_timeout`
- [ ] Background task tracking + shutdown cancellation
- [ ] OOM retry escalation (embedder + reranker)
- [ ] Cache TTL
- [ ] Multi-statement transaction safety in state_store

### P5 — Deployment Infrastructure
- [ ] Delete `requirements.txt` (single source in pyproject.toml)
- [ ] Generate lock file
- [ ] Dockerfile + docker-compose
- [ ] CI/CD pipeline

### Conditional
- T4.1: HyDE — only if Recall@5 < 0.6 after bge-m3 upgrade
- T4.2: MMR diversity — only if multi_chunk weak

### Architectural (Tier 3, after bge-m3)
- T3.1: Contextual chunk enrichment
- T3.2: Parent-child chunking
- T3.3: Query classification/routing
- T3.5: Adaptive/iterative retrieval
- T3.6: Lost-in-the-middle mitigation
