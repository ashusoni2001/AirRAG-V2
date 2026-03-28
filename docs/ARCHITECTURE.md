# AirRAG-V2 Enterprise -- Architecture Document

**Version:** 2.0
**Last updated:** 2026-03-26
**Codebase:** ~16,000 lines Python, 68 source files, 155 unit tests

This is the ONE document you read to understand the entire system.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Request Flow -- Step by Step](#2-request-flow----step-by-step)
3. [Component Deep Dives](#3-component-deep-dives)
4. [Data Model](#4-data-model)
5. [Configuration Reference](#5-configuration-reference)
6. [Tool Reference](#6-tool-reference)
7. [Security Model](#7-security-model)
8. [File Map](#8-file-map)

---

## 1. System Overview

AirRAG-V2 is an agent-first conversational system. The agent (a ReAct loop)
sits at the center. RAG is one of its tools, not the entire system. The agent
decides when to search documents, look up files, query the knowledge graph,
recall memories, or just answer from its own knowledge.

**Core design principle:** Your Data Never Leaves Your Walls. All LLM inference
can run locally via Ollama or GGUF files. No data is sent to external APIs
unless you explicitly configure a cloud LLM provider.

```
                         CHANNELS
    +------------------+  +------------------+  +------------------+
    |   WhatsApp       |  |   Telegram       |  |   Web / Gradio   |
    |  (Cloud API)     |  |  (Bot API)       |  |  (localhost:7860) |
    +--------+---------+  +--------+---------+  +--------+---------+
             |                     |                     |
             |  webhook POST       |  webhook POST       |  HTTP / WS
             v                     v                     v
    +------------------------------------------------------------------+
    |                        FastAPI Server                             |
    |  POST /webhooks/whatsapp   POST /webhooks/telegram               |
    |  POST /chat    WS /ws/chat    POST /documents/upload             |
    |  GET /health   GET /sessions  GET /documents  Admin endpoints    |
    +-----+-----------------------------+------------------------------+
          |                             |
          v                             v
    +------------------+     +--------------------+
    |  Message Router  |     | ApplicationContext  |
    |  (channels/      |     | (app.py)           |
    |   router.py)     |     | - config           |
    |  - resolve user  |     | - llm_client       |
    |  - handle media  |     | - state_store      |
    |  - voice pipeline|     | - knowledge_store  |
    |  - doc upload    |     | - engine           |
    +--------+---------+     | - embedder(s)      |
             |               | - indexer(s)       |
             v               | - graph_store      |
    +------------------------------------------------------------------+
    |                   Conversation Engine                             |
    |                   (conversation/engine.py)                        |
    |                                                                  |
    |   ReAct Loop:                                                    |
    |   1. Build context (system prompt + memories + history + query)   |
    |   2. Call LLM                                                    |
    |   3. If tool_calls -> execute tools -> feed results -> goto 2    |
    |   4. If final text -> self-reflection check -> yield response    |
    |                                                                  |
    |   Max iterations: 10 (configurable)                              |
    |   Self-reflection: triggers on [UNCERTAIN] tag                   |
    +--------+---------+--------+--------+--------+--------+-----------+
             |         |        |        |        |        |
             v         v        v        v        v        v
    +--------+--+ +----+---+ +-+------+ ++------+ +-------++ +--------+
    |rag_search | |analyze  | |doc     | |graph  | |memory | |history |
    |           | |_data    | |_lookup | |_search| |_recall| |        |
    +-+-------+-+ +----+---+ +---+----+ +---+---+ +---+---+ +---+----+
      |       |        |         |           |         |         |
      v       v        v         v           v         v         v
    +---+  +--+--+  +--+--+  +--+--+     +--+--+  +--+--+  +---+---+
    |Base|  |BGEM3|  |Base |  |Graph|     |State|  |State|  |State  |
    |pipe|  |pipe |  |know.|  |Store|     |Store|  |Store|  |Store  |
    |line|  |line |  |store|  |JSON |     |vec  |  |FTS5 |  |turns  |
    +--+-+  +--+--+  +--+--+  +-----+     +-----+  +-----+  +-------+
       |       |        |
       v       v        v
    +--+-------+--------+-----+
    |       LanceDB            |     +------------------+
    |  chunks    | chunks_m3   |     |     SQLite       |
    |  (base)    | (BGEM3)     |     |  state.db        |
    +--------------+-----------+     |  knowledge.db    |
                                     |  (documents tbl) |
    +-----------+                    +------------------+
    |  LLM      |
    |  Client   |
    +-+--+--+--++
      |  |  |  |
      v  v  v  v
    OpenAI  Anthropic  Ollama  Local GGUF
    (API)   (API)      (native (llama-cpp)
                       /api/chat)

    +-------------------+     +-------------------+
    |   Voice Pipeline  |     | Ingestion Pipeline |
    | ASR: Whisper      |     | Parse: Docling /   |
    | TTS: Edge-TTS     |     |   pdfplumber /     |
    | 99 languages      |     |   Marker           |
    +-------------------+     | Chunk: RCTS        |
                              | Embed: BGE-M3      |
                              | Store: LanceDB     |
                              +-------------------+

    +-------------------+
    |  Auth / Perms     |
    |  Role: Admin /    |
    |    Employee       |
    |  Per-doc download |
    |    permissions    |
    +-------------------+
```

### Component Summary Table

| Component           | What it does                                  | Key file(s)                          |
|---------------------|-----------------------------------------------|--------------------------------------|
| ApplicationContext   | Holds all shared resources, init/shutdown      | `src/airrag/app.py`                  |
| ConversationEngine   | ReAct agent loop, tool dispatch                | `src/airrag/conversation/engine.py`  |
| LLMClient            | Unified interface to 4 LLM backends            | `src/airrag/llm/client.py`           |
| MessageRouter        | Routes channel messages to engine               | `src/airrag/channels/router.py`      |
| WhatsApp Adapter     | Parse/send WhatsApp messages                   | `src/airrag/channels/whatsapp/`      |
| Telegram Adapter     | Parse/send Telegram messages                   | `src/airrag/channels/telegram/`      |
| RAG Pipeline (Base)  | BM25 + Dense + RRF + Rerank                   | `src/airrag/tools/rag_search.py`     |
| RAG Pipeline (BGEM3) | Dense + Sparse + ColBERT + CrossEncoder        | `src/airrag/tools/bgem3_rag_search.py`|
| KnowledgeStore       | SQLite docs + LanceDB vectors                 | `src/airrag/store/knowledge_store.py`|
| BGEM3Store           | LanceDB vectors + sparse index                | `src/airrag/store/bgem3_store.py`    |
| StateStore           | Sessions, turns, memories, users, perms        | `src/airrag/store/state_store.py`    |
| GraphStore           | NetworkX knowledge graph + JSON persistence    | `src/airrag/graph/store.py`          |
| Indexer              | Parse -> chunk -> embed -> store               | `src/airrag/index/indexer.py`        |
| Voice Pipeline       | Whisper ASR + Edge TTS                         | `src/airrag/voice/pipeline.py`       |

---

## 2. Request Flow -- Step by Step

### 2a. Text Message via WhatsApp

1. **Meta webhook fires** -- POST to `/webhooks/whatsapp`. `webhook.py:84`
2. **Signature verification** -- HMAC-SHA256 on `X-Hub-Signature-256`. `webhook.py:94-100`
3. **Deduplication** -- LRU cache (5000 entries). `webhook.py:111-120`
4. **ACK immediately** -- Returns 200 within 5s. Background `asyncio.create_task`. `webhook.py:123-127`
5. **Parse incoming** -- `WhatsAppAdapter.parse_incoming()` extracts sender, text, type. `adapter.py:80-190`
6. **Router receives** -- `MessageRouter.handle_message()`. `router.py:43`
7. **Resolve user** -- `get_or_create_user()` auto-creates as employee. `router.py:61-65`, `state_store.py:605-639`
8. **Route by type** -- TEXT -> `_run_engine()`. `router.py:82-87`
9. **Run engine** -- Session `channel_{user_id}`, calls `engine.run_turn()`. `router.py:117-138`
10. **Save user turn** -- Persisted to SQLite `turns`. `engine.py:126`
11. **Retrieve memories** -- Semantic + FTS5 search. `engine.py:129-132`
12. **Build context** -- System prompt + memories + history + message within token budget. `context.py:60-104`
13. **ReAct iteration 1** -- LLM called with tool definitions. `engine.py:169`
14. **LLM calls rag_search** -- Returns tool_calls.
15. **Tool execution** -- `_execute_tool()` dispatches to handler, injects `_user_id`. `engine.py:654-683`
16. **RAG pipeline runs** (BGEM3): Encode query -> Stage 1 (Dense+Sparse+RRF, 100 candidates) -> Stage 2 (ColBERT MaxSim, 20) -> Stage 3 (CrossEncoder, 5) -> Citations.
17. **Tool result returned** -- Appended as TOOL message, loop back. `engine.py:193-207`
18. **ReAct iteration 2** -- LLM generates final answer with [1], [2] citations.
19. **Self-reflection** -- `[UNCERTAIN]` tag triggers one retry. `engine.py:211-216`
20. **Source appendage** -- Engine appends **Sources:** if LLM omitted them. `engine.py:219-220`
21. **Save assistant turn** -- Persisted to turns table. `engine.py:232-235`
22. **Memory extraction** -- Background task extracts facts. `engine.py:245-249`
23. **Deliver response** -- Scans for `[DOWNLOAD:path]` markers, sends files. `router.py:89-115`
24. **Send text** -- Splits at 4096 chars, POSTs to Meta API. `adapter.py:194-204`


### 2b. Voice Message via Telegram

1. **Webhook fires** -- POST `/webhooks/telegram`. `telegram/webhook.py:46`
2. **Parse incoming** -- Detects `voice` key, returns `IncomingMessage(VOICE)`. `telegram/adapter.py:112-123`
3. **Route to voice** -- `_handle_voice_message()`. `router.py:78-79`
4. **Download** -- `TelegramAdapter.download_media(file_id)` via getFile API. `telegram/adapter.py:208-228`
5. **ASR** -- `WhisperASR.transcribe()` (faster-whisper). Returns (text, language). `voice/pipeline.py:37-52`
6. **Send transcription** -- User sees transcribed text in italic. `router.py:188-191`
7. **Run engine** -- Same as WhatsApp steps 9-22.
8. **Deliver text** -- Via Telegram adapter.
9. **TTS** -- `generate_voice_reply()` via Edge-TTS -> MP3. `voice/pipeline.py:55-71`
10. **Send audio** -- `TelegramAdapter.send_audio()`. `telegram/adapter.py:189-204`
11. **Cleanup** -- Temp file deleted. `router.py:211`


### 2c. Document Request (document_lookup flow)

User asks: "Send me the GST 2021 file".

1. Message arrives, proceeds through steps 1-13 as above.
2. LLM calls `document_lookup` with `{"query": "GST 2021"}`.
3. `_search_documents()` scores documents by query-term overlap in filename. `document_lookup.py:25-68`
4. Permission check: admin = all access; employee = needs explicit grant. `document_lookup.py:130-146`
5. Results formatted with `[DOWNLOAD:/path]` markers for accessible docs. `document_lookup.py:71-111`
6. Router delivers: WhatsApp/Telegram extracts markers and sends files as attachments (`router.py:89-115`). Web/Gradio converts to clickable links.

---

## 3. Component Deep Dives

### 3.1 ApplicationContext

**What it does:** Single container for all shared resources. Replaces scattered global state. Manages initialization order and teardown.

**Key file:** `src/airrag/app.py` -- class `ApplicationContext`

**Initialization order** (`ctx.initialize(provider)`):
1. Load/validate `AirRAGConfig` from TOML
2. Connect `StateStore` (SQLite WAL)
3. Create `LLMClient` for the chosen provider
4. Create `ConversationEngine`
5. Create `Embedder` (GPU or CPU depending on BGEM3 mode)
6. Connect `KnowledgeStore` (LanceDB + SQLite)
7. Create `Indexer`
8. Create `MemoryManager`
9. Initialize RAG pipeline (Base or BGEM3)
10. Load `GraphStore` from JSON
11. Register all tools with the engine

**Important:** When BGEM3 is enabled, the base embedder runs on CPU (FastEmbed fallback) to avoid loading BGE-M3 twice on GPU. The BGEM3Embedder handles GPU-accelerated encoding.


### 3.2 ConversationEngine

**What it does:** Orchestrates the ReAct agent loop. Builds context, calls LLM, dispatches tools, handles self-reflection, manages citations.

**Key file:** `src/airrag/conversation/engine.py` -- class `ConversationEngine`

**Two entry points:**
- `run_turn()` -- non-streaming. Yields TurnEvent objects after full LLM response.
- `run_turn_stream()` -- streaming. Yields TOKEN events as they arrive. Uses a non-streaming probe for the first call (tool detection), then streams subsequent calls.

**ReAct loop:**
```
messages = build_context(system + memories + history + user_message)
for iteration in range(max_iterations):    # default 10
    response = llm.chat(messages, tools)
    if response.tool_calls:
        execute tools, append results, continue
    else:
        if should_reflect(response):       # [UNCERTAIN] check
            append reflection prompt, continue (one retry)
        yield final_response, break
```

**Self-reflection:** Triggered on `[UNCERTAIN]` tag or English uncertainty markers. Only triggers once (iteration 0).

**Citation handling:** Extracts **Sources:** blocks from RAG results, appends if LLM omitted, converts to clickable markdown links when KnowledgeStore available.


### 3.3 LLMClient

**What it does:** Unified interface to 4 LLM backends with retries, timeouts, streaming.

**Key file:** `src/airrag/llm/client.py` -- class `LLMClient`

| Backend    | Library            | Tool calling | Streaming | Protocol           |
|------------|--------------------|--------------|-----------|--------------------|
| OpenAI     | openai SDK         | Native       | Yes       | OpenAI API         |
| Anthropic  | anthropic SDK      | Native       | Yes       | Anthropic API      |
| Ollama     | httpx              | Native       | Yes       | /api/chat NDJSON   |
| Local GGUF | llama-cpp-python   | Native       | Yes       | In-process         |

**Retry:** 3 retries with exponential backoff for timeouts (not Ollama/local), connection errors, 429/5xx.

**Ollama:** Uses native `/api/chat` (not /v1). Passes `think: false`, `options.num_ctx`. 300s min timeout.

**Anthropic:** System message -> separate `system` param. Tool results -> `tool_result` blocks under `user` role.

**Streaming methods:** `chat()` (non-streaming), `chat_stream()` (text only), `chat_stream_full()` (text + tool calls).


### 3.4 ChannelAdapter + MessageRouter

**What it does:** Abstraction between messaging platforms and the engine.

**Key files:** `src/airrag/channels/base.py` (ABC), `src/airrag/channels/router.py`, `channels/whatsapp/`, `channels/telegram/`

**Adapter contract:** `parse_incoming()`, `send_text()`, `send_document()`, `send_audio()`, `download_media()`

**Router flow:** Check init -> get_or_create_user -> route by type (TEXT/VOICE/DOCUMENT)

**Security:** `validate_download_path()` prevents path traversal. `split_text()` handles 4096-char limits.


### 3.5 Tools (All 7)

See Section 6 for detailed specs. Tools are `ToolDef` objects with name, description, JSON Schema parameters, and async handler. Converted to OpenAI function-calling format. Engine injects `_user_id` into every call.


### 3.6 RAG Pipeline (Base)

**Used when:** `bgem3.enabled = false`

**Key files:** `tools/rag_search.py`, `retrieve/retriever.py`, `retrieve/reranker.py`, `retrieve/query_expander.py`, `retrieve/citations.py`

**Stages:** Cache lookup -> Query expansion (keyword + optional semantic) -> Multi-query retrieval (BM25 + Dense + RRF per variant) -> Dedup -> Rerank (CrossEncoder) -> Min score filter -> Citations -> Cache store


### 3.7 RAG Pipeline (BGEM3)

**Used when:** `bgem3.enabled = true`

**Key files:** `tools/bgem3_rag_search.py`, `retrieve/bgem3_retriever.py`, `index/bgem3_embedder.py`, `store/bgem3_store.py`

**Stages:**
- Encode: dense (1024d) + sparse (learned weights) + ColBERT (Nx128d)
- Stage 1: Dense + Sparse + RRF -> 100 candidates
- Stage 2: ColBERT MaxSim rerank -> 20 candidates (optional, CPU only)
- Stage 3: CrossEncoder rerank -> 5 results (optional)
- Citations

**Key difference:** No BM25 (replaced by learned sparse). No query expansion. ColBERT adds fine-grained reranking.

**VRAM:** BGEM3Embedder ~1.1GB GPU, CrossEncoder ~2.1GB GPU, ColBERT ~6MB CPU.


### 3.8 Ingestion Pipeline

**Key files:** `index/indexer.py`, `ingest/parser.py`, `ingest/chunker.py`, `ingest/parsers/*`

**Pipeline:** Parse (auto/docling/pdfplumber/marker + LibreOffice for legacy) -> Chunk (Docling HybridChunker or LangChain RCTS, 512 tokens, 64 overlap) -> Embed (batches of 64) -> Store (LanceDB vectors + SQLite doc record + file archive)

**47 supported formats** including PDF, Office, images, audio/video, structured data.


### 3.9 StateStore

**Key file:** `src/airrag/store/state_store.py` -- SQLite WAL, thread-safe writes.

**Extensions:** sqlite-vec (memory vectors), FTS5 (memory facts)

**Tables:** sessions, turns, memories, memories_fts, vec_memories, users, document_permissions


### 3.10 KnowledgeStore

**Key file:** `src/airrag/store/knowledge_store.py` -- SQLite (documents, cache) + LanceDB (chunks)

**Operations:** add_chunks, search_dense (ANN cosine), search_bm25 (FTS), get_chunks, list_documents, cache get/store


### 3.11 Auth / Permissions

**Key files:** `src/airrag/auth/models.py`, `src/airrag/auth/permissions.py`

| Action          | Admin | Employee              |
|-----------------|-------|-----------------------|
| Download        | Yes   | Explicit grant needed |
| Upload/Delete   | Yes   | No                    |
| Manage users    | Yes   | No                    |
| Chat/search     | Yes   | Yes                   |

Users auto-registered as `employee` on first channel contact. ID: `{channel}_{channel_user_id}`.


### 3.12 Voice Pipeline

**Key files:** `src/airrag/voice/asr.py` (WhisperASR), `tts.py` (EdgeTTS), `pipeline.py` (orchestrator)

**ASR:** faster-whisper, CTranslate2, VAD. Sizes: tiny/base/small/medium/large-v3. Lazy-loaded, thread-safe.

**TTS:** Edge-TTS (free Microsoft service). 400+ voices, 90+ languages. Default voices for 11 Indian languages.

**Optional:** Graceful degradation if faster-whisper/edge-tts not installed.


### 3.13 GraphStore

**Key files:** `src/airrag/graph/store.py`, `extractor.py`

**Structure:** NetworkX DiGraph. Nodes = Entity(name, type, properties, chunk_ids). Edges = Relationship(source, target, relation).

**Extraction:** 1 LLM call per chunk, max 10 entities + 10 relationships. Batched (5 concurrent).

**Persistence:** JSON at `data/knowledge_graph.json`. Crash-safe temp+rename.

**Note:** `graph_search` tool only registered when graph has data (node_count > 0).

---

## 4. Data Model

### 4.1 SQLite: state.db

```
+-------------------+       +-------------------+
| sessions          |       | turns             |
|-------------------|       |-------------------|
| session_id  PK    |<------| session_id  FK    |
| user_id           |       | turn_id  PK AUTO  |
| title             |       | role              |
| created_at        |       | content           |
| updated_at        |       | tool_calls_json   |
+-------------------+       | tool_results_json |
        |                   | token_count       |
        |                   | created_at        |
        |                   +-------------------+
        | (user_id)
        v
+-------------------+       +------------------------+
| users             |       | document_permissions   |
|-------------------|       |------------------------|
| user_id  PK      |<------| user_id  FK            |
| display_name      |       | id  PK AUTO            |
| role              |       | doc_id                 |
| channel           |       | can_download           |
| channel_user_id   |       | granted_by             |
| is_active         |       | granted_at             |
| created_at        |       +------------------------+
| updated_at        |          UNIQUE(user_id, doc_id)
+-------------------+

+-------------------+       +-------------------+       +-------------------+
| memories          |       | memories_fts      |       | vec_memories      |
|-------------------|       | (FTS5 virtual)    |       | (sqlite-vec)      |
| memory_id PK AUTO|       |-------------------|       |-------------------|
| user_id           |       | fact              |       | embedding float[] |
| fact              |       +-------------------+       +-------------------+
| category          |
| confidence        |
| source_session_id |
| source_turn_id    |
| embedding BLOB    |
| created_at        |
| last_accessed     |
| access_count      |
| is_active         |
+-------------------+

Indexes: idx_sessions_user, idx_sessions_updated, idx_turns_session,
         idx_memories_user, idx_memories_category, idx_users_channel,
         idx_doc_perms_user, idx_doc_perms_doc, idx_doc_perms_user_doc (UNIQUE)
```

### 4.2 SQLite: knowledge.db

```
+-------------------+       +-------------------+
| documents         |       | response_cache    |
|-------------------|       |-------------------|
| id  PK AUTO       |       | id  PK AUTO       |
| filename          |       | query_embedding   |
| file_type         |       | query_text        |
| num_pages         |       | response          |
| num_chunks        |       | model_id          |
| size_bytes        |       | created_at        |
| file_path         |       +-------------------+
| created_at        |
+-------------------+
```

### 4.3 LanceDB: chunks (Base pipeline)

```
+---------------------------------------------------+
| chunks (LanceDB table)                            |
|---------------------------------------------------|
| id            INT                                 |
| text          STRING                              |
| vector        FIXED_SIZE_LIST[FLOAT32, 1024]      |
| source        STRING   (filename)                 |
| page_number   INT                                 |
| chapter       STRING                              |
| chunk_type    STRING   ("text"|"table"|"image")   |
| doc_id        INT      (FK to documents)          |
| collection    STRING                              |
| char_offset   INT                                 |
| metadata_json STRING                              |
+---------------------------------------------------+
```

### 4.4 LanceDB: chunks_m3 (BGEM3 pipeline)

```
+---------------------------------------------------+
| chunks_m3 (LanceDB table)                        |
|---------------------------------------------------|
| id            INT                                 |
| text          STRING                              |
| vector        FIXED_SIZE_LIST[FLOAT32, 1024]      |  <- dense embedding
| sparse_json   STRING                              |  <- learned sparse weights
| colbert_blob  BLOB                                |  <- per-token vectors
| source        STRING                              |
| page_number   INT                                 |
| chapter       STRING                              |
| chunk_type    STRING                              |
| doc_id        INT                                 |
| collection    STRING                              |
| char_offset   INT                                 |
| metadata_json STRING                              |
+---------------------------------------------------+

In-memory at runtime:
  SparseInvertedIndex: token_id -> [(chunk_id, weight), ...]
  Built on startup from stored sparse_json values.
```

### 4.5 Graph: knowledge_graph.json

```
{
  "entities": {
    "entity_name": {
      "name": "entity_name",
      "entity_type": "person|location|organization|...",
      "properties": {"key": "value"},
      "source_chunk_ids": [1, 5, 23]
    }
  },
  "relationships": [
    {
      "source": "entity_a",
      "target": "entity_b",
      "relation": "located_in|priced_at|owned_by|...",
      "properties": {},
      "source_chunk_ids": [5]
    }
  ]
}
```

---

## 5. Configuration Reference

Config loaded from `airrag.toml` (TOML format). Missing keys use defaults. Defined in `src/airrag/config.py`.

### 5.1 LLM

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `[llm].provider` | string | "openai" | "openai" / "anthropic" / "local" / "ollama" |
| `[llm].timeout` | float | 120.0 | Max seconds per LLM call (0=none) |

**[llm.openai]:** `api_key_env` ("OPENAI_API_KEY"), `base_url` (None), `model` ("gpt-4o"), `max_tokens` (4096), `temperature` (0.1)

**[llm.anthropic]:** `api_key_env` ("ANTHROPIC_API_KEY"), `model` ("claude-sonnet-4-6"), `max_tokens` (4096), `temperature` (0.1)

**[llm.ollama]:** `base_url` ("http://localhost:11434"), `model` ("llama3.2:1b"), `max_tokens` (4096), `temperature` (0.1), `num_ctx` (8192)

**[llm.local]:** `model_path` (""), `n_ctx` (4096), `n_threads` (4), `n_gpu_layers` (-1 = auto), `flash_attn` (false), `max_gen_tokens` (1024), `temperature` (0.1), `top_p` (0.9)

### 5.2 Embedder

| Field | Default | Description |
|-------|---------|-------------|
| `model_name` | "BAAI/bge-m3" | HuggingFace model |
| `device` | "auto" | "auto"/"cuda"/"cpu"/"mps" |
| `cache_dir` | None | Model cache dir |

### 5.3 Retriever

| Field | Default | Description |
|-------|---------|-------------|
| `bm25_top_k` | 50 | BM25 candidates |
| `dense_top_k` | 50 | Dense ANN candidates |
| `rrf_k` | 60 | RRF fusion constant |
| `rerank_top_k` | 30 | Candidates to reranker |
| `final_top_k` | 5 | Final results |
| `min_relevance_score` | 0.1 | Score threshold |

### 5.4 Reranker

`model_name` ("BAAI/bge-reranker-v2-m3"), `enabled` (true), `backend` ("cross-encoder" or "flashrank")

### 5.5 Parser

`backend` ("auto"/"docling"/"pdfplumber"/"marker"), `quality` ("fast"/"standard"/"full")

- fast: text + basic tables, no OCR
- standard: text + tables + OCR
- full: text + tables + OCR + image/chart description

### 5.6 Chunk

`chunk_size` (512 tokens), `chunk_overlap` (64), `min_chunk_length` (50), `table_rows_per_chunk` (50)

### 5.7 Query Expansion

`enabled` (true), `max_variants` (2), `mode` ("keyword"/"semantic"/"both")

### 5.8 Cache

`enabled` (true), `similarity_threshold` (0.92), `max_entries` (10000)

### 5.9 Conversation

`max_history_turns` (50), `summary_after_turns` (20), `max_agent_iterations` (10), `system_prompt` ("")

### 5.10 Memory

`enabled` (true), `max_memories_per_user` (10000), `similarity_threshold` (0.85), `extraction_enabled` (true), `memories_in_context` (5), `extract_every_n_turns` (3), `min_turn_length` (10)

### 5.11 Storage

`knowledge_db` ("data/knowledge.db"), `state_db` ("data/state.db"), `documents_dir` ("data/documents")

### 5.12 BGEM3

| Field | Default | Description |
|-------|---------|-------------|
| `enabled` | false | Use BGEM3 pipeline |
| `colbert_dim` | 128 | ColBERT projection (128/256/512/1024) |
| `retrieval_mode` | "dense+sparse" | "dense"/"sparse"/"dense+sparse" |
| `use_fp16` | true | FP16 inference |
| `batch_size` | 32 | Embedding batch |

**[bgem3.stages]:** `stage1_top_k` (100), `colbert_rerank` (true), `colbert_top_k` (20), `crossencoder_rerank` (true), `crossencoder_top_k` (5)

### 5.13 WhatsApp

`enabled` (false), `verify_token`, `access_token`, `phone_number_id`, `api_version` ("v21.0"), `app_secret_env` ("WHATSAPP_APP_SECRET"). All secrets overridable via env vars.

### 5.14 Telegram

`enabled` (false), `bot_token`, `bot_token_env` ("TELEGRAM_BOT_TOKEN")

---

## 6. Tool Reference

### 6.1 rag_search

**Purpose:** Search the knowledge base for information relevant to a query.
**When used:** User asks about document content, facts, data, policies.
**File:** `src/airrag/tools/rag_search.py` (Base) or `src/airrag/tools/bgem3_rag_search.py` (BGEM3)
**Parameters:** `query` (string, required), `top_k` (int, default 5), `collection` (string, optional)
**Returns:** Formatted text with citation markers [1], [2] and **Sources:** block.

### 6.2 analyze_data

**Purpose:** Structured data analysis with format-specific instructions.
**When used:** User asks to compare, summarize, tabulate, or analyze data.
**File:** `src/airrag/tools/analyze.py` (Base) or `src/airrag/tools/bgem3_rag_search.py` (BGEM3)
**Parameters:** `query` (string, required), `output_format` (string: "table"/"summary"/"comparison"/"statistics", default "table"), `collection` (string, optional)
**Returns:** Retrieved data plus analysis instructions for the LLM.

### 6.3 document_lookup

**Purpose:** Find documents by name/type and provide download links.
**When used:** User wants to find, download, or get a specific document.
**File:** `src/airrag/tools/document_lookup.py`
**Parameters:** `query` (string, required), `file_type` (string, optional)
**Returns:** Document metadata with `[DOWNLOAD:path]` markers for permitted docs.

### 6.4 graph_search

**Purpose:** Search the knowledge graph for entities and relationships.
**When used:** User asks about connections, relationships, entity properties.
**File:** `src/airrag/tools/graph_search.py`
**Parameters:** `query` (string, required), `entity` (string, optional), `max_hops` (int, default 2)
**Returns:** Entity details, connected entities, graph stats.
**Note:** Only registered when graph has data (node_count > 0).

### 6.5 memory_recall

**Purpose:** Search past memories from previous sessions.
**When used:** User references past preferences, decisions, or context.
**File:** `src/airrag/tools/memory_recall.py`
**Parameters:** `query` (string, required)
**Returns:** List of memories with category, fact, and confidence score.

### 6.6 conversation_history

**Purpose:** Search past conversation turns across all sessions.
**When used:** User asks about previous questions or past discussions.
**File:** `src/airrag/tools/conversation_history.py`
**Parameters:** `query` (string, optional), `last_n` (int, default 10, max 50), `role` (string: ""/"user"/"assistant")
**Returns:** Chronological list of turns with timestamps and session labels.

### 6.7 ask_clarification

**Purpose:** Ask the user a clarifying question when query is ambiguous.
**When used:** Request is too broad, ambiguous, or missing key details.
**File:** `src/airrag/tools/clarify.py`
**Parameters:** `question` (string, required), `options` (array of strings, optional), `reason` (string, optional)
**Returns:** Formatted clarification request with question, reason, and numbered options.
