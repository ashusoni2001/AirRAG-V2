# AirRAG V2 — Production Architecture Design

## 1. Requirements Analysis

### Functional Requirements

| # | Requirement | Priority | Complexity |
|---|------------|----------|------------|
| R1 | Universal document support (PDF, PPT, Excel, HTML, JSON, XML, SQL, INI, OCR) | P0 | High |
| R2 | Conversational agent with persistent cross-session memory | P0 | Done ✓ |
| R3 | Citations — reference to data source (doc, page, section) | P0 | Medium |
| R4 | Analytics — data analysis on user queries | P0 | Medium |
| R5 | End-to-end latency < 5 seconds | P0 | High |
| R6 | Document indexing < 1 min for 1000-page PDF | P0 | High |
| R7 | Image/figure extraction with textual context | V2 | High |
| R8 | API/plugin/DLL/EXE exposure | V2 | Medium |

### Non-Functional Requirements

| # | Requirement | Notes |
|---|------------|-------|
| NF1 | Data confidentiality — self-hosted LLM option | GLM, Qwen, Llama via vLLM |
| NF2 | Multi-document precision — query routing to correct document | Classifier/router needed |
| NF3 | Production-grade — not naive RAG | Advanced retrieval pipeline |
| NF4 | Free/open-source tools preferred | No vendor lock-in |

---

## 2. Current vs Required — Gap Analysis

### What We Have (Naive RAG)

```
PDF/DOCX/TXT → pdfplumber → semchunk → FastEmbed(CPU) → sqlite-vec → BM25+Dense → FlashRank → LLM
```

**Problems:**
1. **3 formats only** — no Excel, PPT, HTML, JSON, XML, SQL, images
2. **Slow parsing** — pdfplumber is character-by-character, opens PDF twice
3. **Slow embedding** — FastEmbed on CPU, 200s for 700 chunks
4. **No table extraction** — tables become garbled text
5. **No images** — completely lost
6. **No query routing** — searches entire corpus, no document targeting
7. **No query rewriting** — user query goes straight to search
8. **sqlite-vec limitations** — no hybrid search natively, manual FTS5 bolting

### What We Need

```
Any Document → Docling(GPU) → Smart Chunking → sentence-transformers(GPU) → LanceDB →
  Query Router → Multi-Query → Hybrid Search → ColBERT Rerank → LLM with Citations
```

---

## 3. New Tech Stack

### Document Processing Layer

| Component | Current | New | Why |
|-----------|---------|-----|-----|
| PDF Parser | pdfplumber (slow, text-only) | **Docling** (IBM) | 10x faster, extracts tables/images, GPU-accelerated, handles 15+ formats |
| Table Extraction | None | **Docling TableFormer** | ML-based, trained on 1M+ tables, preserves structure |
| OCR | None | **Docling built-in OCR** | Uses EasyOCR/Tesseract internally, handles scanned PDFs |
| PPT/Excel | None | **Docling** | Native PPTX, XLSX support |
| HTML | None | **Docling** + **BeautifulSoup** fallback | Docling handles HTML natively |
| JSON/XML/INI | None | **Custom lightweight parsers** | Simple text extraction, no ML needed |
| SQL Database | None | **SQLAlchemy schema inspector** | Read schema + sample data, convert to text |
| Image Analysis | None | **Docling** (V1: extract + OCR) → **Vision LLM** (V2) | Docling extracts images with captions; V2 adds LLM vision |

### Embedding Layer

| Component | Current | New | Why |
|-----------|---------|-----|-----|
| Embedder | FastEmbed bge-small (CPU, 384d) | **sentence-transformers** bge-m3 (GPU, 1024d) | 10-50x faster on GPU, better retrieval quality, multilingual |
| Serving | In-process | **In-process with GPU** (or Infinity server for scale) | Direct CUDA, no network overhead |
| Batch Size | 500 | **Dynamic based on VRAM** | Maximize GPU utilization |

**Indexing Speed Estimate (New Pipeline):**
```
1000-page PDF:
  Docling parse (GPU):     ~20-30s  (vs 70s pdfplumber)
  Smart chunking:          ~2s      (same)
  GPU embedding (bge-m3):  ~10-15s  (vs 200s CPU FastEmbed)
  LanceDB store:           ~3s      (vs 5s sqlite-vec)
  ─────────────────────────────────
  Total:                   ~35-50s  ✓ Under 1 minute
```

### Vector Store Layer

| Component | Current | New | Why |
|-----------|---------|-----|-----|
| Vector DB | sqlite-vec + manual FTS5 | **LanceDB** | Native hybrid search (vector + FTS + reranking), zero-setup embedded, faster, production-ready |
| State DB | SQLite (state_store.py) | **SQLite** (keep) | Perfect for sessions/turns/memories, no change needed |

**Why LanceDB over Qdrant?**
- Embedded (no server process) — simpler deployment, like SQLite for vectors
- Native hybrid search (BM25 + vector + reranking in one query)
- Apache Arrow format — columnar, memory-mapped, fast
- When you need server-mode later, LanceDB Cloud exists

### Retrieval Layer

| Component | Current | New | Why |
|-----------|---------|-----|-----|
| Search | BM25 + Dense + manual RRF | **LanceDB hybrid search** | Built-in fusion, one call |
| Reranker | FlashRank TinyBERT | **ColBERT reranker** (or cross-encoder) | Much higher precision, worth the 50ms cost |
| Query Expansion | Keyword stemming only | **LLM query rewriting** + multi-query | LLM generates 3 search variants |
| Query Router | None | **Embedding-based document classifier** | Routes query to relevant document collection |

### LLM Layer

| Component | Current | New | Why |
|-----------|---------|-----|-----|
| Cloud LLMs | OpenAI + Anthropic | **Same** (keep) | Works well |
| Self-hosted | llama-cpp-python (single request) | **vLLM** | OpenAI-compatible API, batching, tool calling, serves GLM/Qwen/Llama |
| Local dev | llama-cpp-python | **Ollama** (simpler) or keep llama-cpp | For local development/testing |

### API Layer

| Component | Current | New | Why |
|-----------|---------|-----|-----|
| UI | Gradio | **Gradio** (keep for now) | Works for prototype |
| API | None | **FastAPI** (V2) | REST + WebSocket for production |

---

## 4. Architecture Design

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                          │
│  Gradio UI  │  FastAPI REST (V2)  │  WebSocket (V2)         │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    AGENT ORCHESTRATOR                         │
│                                                              │
│  ConversationEngine (ReAct Loop)                            │
│    ├── Memory Manager (retrieve before, extract after)      │
│    ├── Query Router (classify → target collection)          │
│    ├── Tool Registry (rag_search, analyze, memory, etc.)    │
│    └── Citation Tracker (source attribution)                │
│                                                              │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    RETRIEVAL LAYER                            │
│                                                              │
│  Query Rewriter (LLM) → Multi-Query Generator               │
│       │                                                      │
│       ▼                                                      │
│  LanceDB Hybrid Search (Vector + BM25 in one call)          │
│       │                                                      │
│       ▼                                                      │
│  Reranker (ColBERT or Cross-Encoder)                        │
│       │                                                      │
│       ▼                                                      │
│  Citation Formatter (doc → page → section → chunk)          │
│                                                              │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    STORAGE LAYER                             │
│                                                              │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │   LanceDB       │  │   SQLite         │                  │
│  │   (Knowledge)   │  │   (State)        │                  │
│  │                 │  │                  │                   │
│  │  - Documents    │  │  - Sessions      │                  │
│  │  - Chunks       │  │  - Turns         │                  │
│  │  - Embeddings   │  │  - Memories      │                  │
│  │  - Collections  │  │  - Memory FTS    │                  │
│  │  - FTS Index    │  │  - Memory Vecs   │                  │
│  └─────────────────┘  └─────────────────┘                   │
│                                                              │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                  INGESTION PIPELINE                           │
│                                                              │
│  File/URL/DB → Docling (GPU) → Smart Chunker → Embedder    │
│                                    │              (GPU)      │
│  Supported:                        │                         │
│  PDF, DOCX, PPTX, XLSX,          Strategies:               │
│  HTML, JSON, XML, INI,           - Text: semantic chunks    │
│  SQL schema, Images (OCR)        - Tables: row groups       │
│                                  - Code: function-level     │
│                                  - Mixed: element-aware     │
│                                                              │
└──────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                     LLM LAYER                                │
│                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                  │
│  │ Cloud    │  │ Self-Host│  │ Local    │                   │
│  │ OpenAI   │  │ vLLM     │  │ Ollama   │                  │
│  │ Anthropic│  │ (GLM,    │  │ (dev)    │                  │
│  │          │  │  Qwen,   │  │          │                  │
│  │          │  │  Llama)  │  │          │                  │
│  └──────────┘  └──────────┘  └──────────┘                  │
│         All use OpenAI-compatible API format                │
└──────────────────────────────────────────────────────────────┘
```

### Query Flow (Detailed)

```
User: "What were Q3 revenue trends across all product lines?"
                │
                ▼
    ┌───────────────────────┐
    │ 1. MEMORY INJECTION   │  Retrieve relevant memories
    │    "User works at     │  from past sessions
    │     Acme Corp,        │
    │     tracks revenue"   │
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 2. AGENT DECISION     │  LLM sees: query + memories + tools
    │    "I need financial  │  Decides: call rag_search
    │     data → rag_search"│
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 3. QUERY ROUTER       │  Classifies query → target collection
    │    "revenue" + "Q3"   │  → routes to "financial_reports" collection
    │    → financial_reports│  (skips "hr_docs", "tech_specs")
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 4. QUERY REWRITER     │  LLM generates search variants:
    │    Q1: "Q3 July-Sep   │  - Better semantic coverage
    │        2024 revenue"  │  - Different phrasings
    │    Q2: "third quarter │  - Specific terms
    │        product line   │
    │        sales figures" │
    │    Q3: "revenue trend │
    │        analysis by    │
    │        product"       │
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 5. HYBRID SEARCH      │  For EACH query variant:
    │    LanceDB:           │  - Vector similarity (bge-m3)
    │    vector + BM25      │  - Keyword matching (BM25)
    │    → merged results   │  - Fused scoring
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 6. RERANK             │  Cross-encoder or ColBERT
    │    Top 50 → Top 5     │  rescores for precision
    │    with citations     │  attaches source metadata
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 7. GENERATE ANSWER    │  LLM receives: query + 5 chunks with citations
    │    + CITATIONS        │  Generates answer with [Source: doc, p.X] refs
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 8. SELF-CHECK         │  Agent evaluates: "Is my answer complete?"
    │    (optional loop)    │  → No? Search again with refined query
    │                       │  → Yes? Return to user
    └───────────┬───────────┘
                │
                ▼
    ┌───────────────────────┐
    │ 9. BACKGROUND TASKS   │  - Extract memories from this turn
    │                       │  - Update document access stats
    │                       │  - Cache this query-answer pair
    └───────────────────────┘
```

---

## 5. Smart Chunking Strategy

Different document types need different chunking:

```
┌──────────────┬────────────────────────────────────────────┐
│ Content Type │ Chunking Strategy                          │
├──────────────┼────────────────────────────────────────────┤
│ Prose/Text   │ Semantic chunking (sentence boundaries)   │
│              │ 1500 chars, overlap 300                    │
│              │ Prefix: [Doc: X | Page: Y | Section: Z]   │
│              │                                            │
│ Tables       │ Keep table intact if < 3000 chars          │
│              │ Split by row groups if larger               │
│              │ Convert to Markdown table format            │
│              │ Prefix: [Table from Doc: X, Page: Y]       │
│              │                                            │
│ Code/Config  │ Split by function/class/section            │
│              │ Preserve complete blocks                    │
│              │ Prefix: [Code: filename, lines X-Y]        │
│              │                                            │
│ JSON/XML     │ Split by top-level objects/elements        │
│              │ Preserve structure within chunks            │
│              │                                            │
│ Excel        │ Sheet-by-sheet, then row groups            │
│              │ Headers repeated in each chunk              │
│              │ Numeric columns preserved for analytics     │
│              │                                            │
│ Images       │ OCR text + caption as chunk                │
│              │ Store image path for retrieval              │
│              │ Prefix: [Image: description, Page: Y]      │
│              │                                            │
│ SQL Schema   │ One chunk per table (DDL + sample rows)    │
│              │ Relationships as separate chunk             │
└──────────────┴────────────────────────────────────────────┘
```

---

## 6. Document Collections (Query Routing)

Instead of one flat index, documents are organized into **collections**:

```
LanceDB
  ├── collection: "financial_reports"
  │     ├── Q3_2024_report.pdf  (485 chunks)
  │     └── annual_report.xlsx  (120 chunks)
  │
  ├── collection: "technical_docs"
  │     ├── api_spec.json       (89 chunks)
  │     └── architecture.docx   (200 chunks)
  │
  ├── collection: "hr_policies"
  │     └── handbook.pdf        (340 chunks)
  │
  └── collection: "all"  ← fallback, searches everything
```

**Router logic:**
1. Embed the user query
2. Compare against collection-level summary embeddings
3. Route to top-1 or top-2 most relevant collections
4. If confidence is low → search "all"

---

## 7. New Tech Stack — Complete List

### Core (All Free & Open-Source)

| Component | Tool | License | GPU? | Notes |
|-----------|------|---------|------|-------|
| Document Parsing | **Docling** 2.x | MIT | Yes | PDF, DOCX, PPTX, XLSX, HTML, images |
| Custom Parsers | Built-in | — | No | JSON, XML, INI, SQL (simple text extraction) |
| Chunking | **semchunk** + custom | MIT | No | Element-aware chunking by content type |
| Embeddings | **sentence-transformers** (bge-m3) | Apache 2.0 | Yes | 1024-dim, multilingual, GPU-accelerated |
| Vector Store | **LanceDB** | Apache 2.0 | N/A | Embedded, hybrid search, zero-setup |
| State Store | **SQLite** | Public Domain | No | Sessions, turns, memories (keep existing) |
| Reranker | **Cross-encoder** (ms-marco) | Apache 2.0 | Yes | Or FlashRank for CPU-only |
| Cloud LLM | **OpenAI** / **Anthropic** | Paid API | — | For cloud deployment |
| Self-hosted LLM | **vLLM** | Apache 2.0 | Yes | Serves GLM, Qwen, Llama with tool calling |
| Local LLM (dev) | **Ollama** or **llama-cpp** | MIT | Yes | For development/testing |
| OCR | **Docling built-in** | MIT | Yes | EasyOCR internally, handles scanned PDFs |
| UI | **Gradio** | Apache 2.0 | No | Quick prototype UI |
| API (V2) | **FastAPI** | MIT | No | REST + WebSocket |

### Python Dependencies (New)

```
# Replace
- pdfplumber        → docling
- fastembed          → sentence-transformers
- sqlite-vec         → lancedb
- FlashRank          → sentence-transformers cross-encoder (or keep FlashRank for CPU)

# Add
+ docling            (document parsing)
+ lancedb            (vector store)
+ sentence-transformers  (GPU embeddings)
+ torch              (GPU support for embeddings)

# Keep
= openai             (cloud LLM)
= anthropic          (cloud LLM)
= semchunk           (text chunking)
= numpy              (numerics)
= gradio             (UI)

# Remove
- pdfplumber         (replaced by Docling)
- python-docx        (replaced by Docling)
- fastembed           (replaced by sentence-transformers)
- sqlite-vec          (replaced by LanceDB)
```

### Free Alternatives Summary

| Need | Paid Option | Free Alternative We'll Use |
|------|------------|---------------------------|
| Document parsing | Unstructured.io Pro ($$$) | **Docling** (MIT, free) |
| Vector DB | Pinecone ($$$) | **LanceDB** (Apache 2.0, free) |
| Embeddings | OpenAI embeddings ($0.13/1M tokens) | **sentence-transformers** (free, local) |
| LLM | GPT-4o ($$$) | **vLLM + Qwen/GLM** (free, self-hosted) |
| OCR | Google Vision API ($$$) | **Docling OCR** (free) or Tesseract |
| Reranking | Cohere Rerank ($$$) | **Cross-encoder** (free, local) |

**Total cost of the stack: $0** (excluding GPU hardware and optional cloud LLM API calls)

---

## 8. Implementation Plan — Phased

### Phase 0: Foundation Reset (Current Session)
**Goal:** Replace core infrastructure without breaking existing features.

| # | Task | Files | Effort |
|---|------|-------|--------|
| 0.1 | Install new deps (docling, lancedb, sentence-transformers, torch) | pyproject.toml, requirements.txt | Small |
| 0.2 | GPU Embedder — sentence-transformers with CUDA + fallback to CPU | src/airrag/index/embedder.py | Medium |
| 0.3 | LanceDB Knowledge Store — replace sqlite-vec for chunks/embeddings | src/airrag/store/knowledge_store.py | Medium |
| 0.4 | Benchmark: embed 1000 chunks GPU vs CPU | scripts/benchmark.py | Small |
| 0.5 | Migrate existing data (if any worth keeping) | scripts/migrate.py | Small |

### Phase 1: Universal Document Ingestion
**Goal:** Parse any document type, extract tables and images, index in under 1 minute.

| # | Task | Files | Effort |
|---|------|-------|--------|
| 1.1 | Docling parser — PDF, DOCX, PPTX, XLSX, HTML, images | src/airrag/ingest/parsers/docling_parser.py | Medium |
| 1.2 | Custom parsers — JSON, XML, INI, SQL schema | src/airrag/ingest/parsers/structured.py | Small |
| 1.3 | Element-aware chunking — different strategies per content type | src/airrag/ingest/chunker.py (rewrite) | Medium |
| 1.4 | Table preservation — Markdown table format in chunks | src/airrag/ingest/chunker.py | Medium |
| 1.5 | Image extraction — OCR text + image path stored | src/airrag/ingest/parsers/docling_parser.py | Medium |
| 1.6 | Parallel ingestion pipeline — parse + embed concurrently | src/airrag/index/indexer.py (rewrite) | Medium |
| 1.7 | Benchmark: 1000-page PDF indexing time | scripts/benchmark.py | Small |

### Phase 2: Advanced Retrieval
**Goal:** Query routing, rewriting, and precise multi-document retrieval.

| # | Task | Files | Effort |
|---|------|-------|--------|
| 2.1 | Document collections in LanceDB | src/airrag/store/knowledge_store.py | Medium |
| 2.2 | Query router — classify query → target collection | src/airrag/retrieve/router.py | Medium |
| 2.3 | LLM query rewriter — generate search variants | src/airrag/retrieve/query_rewriter.py | Medium |
| 2.4 | LanceDB hybrid search — vector + BM25 in one call | src/airrag/retrieve/retriever.py (rewrite) | Medium |
| 2.5 | Cross-encoder reranker (GPU) | src/airrag/retrieve/reranker.py (rewrite) | Small |
| 2.6 | Citation tracking — source doc, page, section in results | src/airrag/retrieve/citations.py | Medium |
| 2.7 | Benchmark: retrieval latency < 500ms | scripts/benchmark.py | Small |

### Phase 3: Analytics & Agent Upgrades
**Goal:** Data analysis, self-reflection, production agent behavior.

| # | Task | Files | Effort |
|---|------|-------|--------|
| 3.1 | Analytics tool — structured data analysis, table generation | src/airrag/tools/analyze.py (rewrite) | Medium |
| 3.2 | Self-reflective RAG — agent checks answer quality | src/airrag/conversation/engine.py | Medium |
| 3.3 | Multi-step reasoning — agent can search multiple times | Already exists (ReAct loop) | — |
| 3.4 | Clarification tool — agent asks follow-up questions | src/airrag/tools/clarify.py | Small |

### Phase 4: LLM Serving & API (V2)
**Goal:** Self-hosted LLM, production API.

| # | Task | Files | Effort |
|---|------|-------|--------|
| 4.1 | vLLM integration — OpenAI-compatible self-hosted serving | src/airrag/llm/client.py (extend) | Medium |
| 4.2 | FastAPI REST endpoints | src/airrag/api/ | Medium |
| 4.3 | WebSocket streaming | src/airrag/api/ | Medium |
| 4.4 | Image analysis via Vision LLM | src/airrag/tools/vision.py | Medium |

---

## 9. What We Keep vs What We Replace

```
KEEP (proven, working well):
  ✓ src/airrag/config.py           — config system (extend for new components)
  ✓ src/airrag/types.py            — core types (extend, don't replace)
  ✓ src/airrag/hardware.py         — GPU detection
  ✓ src/airrag/llm/client.py       — LLM client (extend for vLLM)
  ✓ src/airrag/store/state_store.py — sessions, turns, memories (keep as-is)
  ✓ src/airrag/conversation/       — engine, context, memory (keep as-is)
  ✓ src/airrag/tools/base.py       — tool framework
  ✓ ui/app.py                      — Gradio UI (minor updates)

REPLACE (upgrade to production):
  ✗ src/airrag/index/embedder.py      → GPU sentence-transformers
  ✗ src/airrag/index/indexer.py       → Parallel pipeline with Docling
  ✗ src/airrag/store/knowledge_store.py → LanceDB
  ✗ src/airrag/ingest/parsers/*       → Docling unified parser
  ✗ src/airrag/ingest/chunker.py      → Element-aware chunking
  ✗ src/airrag/retrieve/retriever.py  → LanceDB hybrid search
  ✗ src/airrag/retrieve/reranker.py   → Cross-encoder (GPU)
  ✗ src/airrag/retrieve/query_expander.py → LLM query rewriter

ADD (new capabilities):
  + src/airrag/retrieve/router.py     — Query routing to collections
  + src/airrag/retrieve/citations.py  — Citation tracking
  + src/airrag/ingest/parsers/structured.py — JSON/XML/INI/SQL parsers
```

---

## 10. Latency Budget

**Target: End-to-end < 5 seconds**

| Step | Budget | How |
|------|--------|-----|
| Memory retrieval | 50ms | LanceDB vector search (embedded, fast) |
| Query rewriting | 500ms | Single LLM call, short output |
| Query routing | 100ms | Embedding similarity against collection summaries |
| Hybrid search | 200ms | LanceDB vector + BM25, single call |
| Reranking | 200ms | Cross-encoder on top-20 candidates |
| LLM generation | 2-3s | Cloud API or vLLM self-hosted |
| Overhead | 200ms | Network, serialization, context assembly |
| **Total** | **~3.5-4.5s** | **✓ Under 5s** |

**Indexing budget (1000-page PDF):**

| Step | Budget | How |
|------|--------|-----|
| Docling parse (GPU) | 25s | ML-based layout analysis + OCR |
| Element-aware chunking | 3s | In-memory processing |
| GPU embedding (bge-m3) | 15s | Batch embed ~800 chunks on RTX 4070 |
| LanceDB storage | 5s | Bulk insert with Arrow format |
| **Total** | **~48s** | **✓ Under 1 minute** |

---

## 11. Key Architecture Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Vector DB | LanceDB (embedded) over Qdrant (server) | Zero-setup, hybrid search built-in, sufficient for our scale |
| Embedder | sentence-transformers over FastEmbed | GPU support, better models (bge-m3), more control |
| Doc Parser | Docling over Unstructured | Fully free (Unstructured locks features behind paywall), better table extraction |
| Query Routing | Embedding-based over LLM-based | Faster (100ms vs 1s), good enough accuracy |
| Self-hosted LLM | vLLM over llama-cpp | Production batching, OpenAI-compatible API, multi-model |
| Chunking | Element-aware over fixed-size | Tables stay intact, code stays complete, prose splits at sentences |
| Reranker | Cross-encoder over ColBERT | Simpler, sufficient quality, lower storage overhead |
| GraphQL | Not needed | REST + WebSocket covers all use cases; GraphQL adds complexity without benefit for this domain |

### A Note on GraphQL
GraphQL is an API query language (like REST but client picks fields). It's **not related to Graph RAG** (knowledge graphs). For our use case:
- **REST API** (FastAPI) is simpler, faster, and covers all endpoints
- **WebSocket** handles streaming responses
- GraphQL would add complexity without meaningful benefit
- If graph-based retrieval is needed later, that's **Graph RAG** (entity extraction + knowledge graphs), not GraphQL

---

## 12. Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| Docling is newer, less battle-tested | Keep pdfplumber as fallback parser; Docling failures gracefully degrade |
| torch adds ~2GB to install | Required for GPU embeddings; worth the tradeoff for 10x speed |
| LanceDB migration from sqlite-vec | Write migration script; old data is small (one test document) |
| vLLM requires significant VRAM | Only for self-hosted production; keep llama-cpp for local dev |
| bge-m3 (1024-dim) uses more storage than bge-small (384-dim) | LanceDB handles this efficiently with compression; storage is cheap |

---

## Implementation Status

**All phases implemented as of Session 5 (2026-03-09).**

| Phase | Status | Key Outcomes |
|-------|--------|-------------|
| Phase 0: Foundation | DONE | GPU embedder (12x speedup), LanceDB, CUDA PyTorch 2.10 |
| Phase 1: Ingestion | DONE | Docling (OCR on, pypdfium2 backend), 19 formats, smart routing, user-selectable parser |
| Phase 2: Retrieval | DONE (5/6) | Hybrid search, cross-encoder reranker, citations, LLM query rewriter. 2.2 Query Router optional. |
| Phase 3: Analytics | DONE | Analytics rewrite, self-reflective RAG, clarification tool |
| Phase 4: API | DONE | Ollama integration, FastAPI REST (10 endpoints), WebSocket streaming |

**Benchmarks achieved:**
- Jane Eyre (813pg): 80.5s indexing, 10 pages/sec (pdfplumber)
- ML Book (564pg): 163.9s indexing, 34 tables + 356 code blocks extracted (Docling)
- GPU embedding: 508 texts/sec (12.1x vs CPU)
- Hybrid search: 109-475ms per query

**Pending:** End-to-end smoke test with API key, optional Phase 2.2 query router.

---

## 13. V3 RAG Quality Upgrade (2026-03-10)

### Overview

A comprehensive audit (see `AirRag-Assement1.md`) identified the three weakest components in the RAG pipeline: embedding model, chunking strategy, and reranker. Each was operating at the lowest quality tier available, compounding to an estimated 30-40% retrieval quality loss. All three were upgraded.

### 13.1 Embedding Model Upgrade

| Property | Before (V2) | After (V3) |
|----------|------------|------------|
| Model | BAAI/bge-small-en-v1.5 | **BAAI/bge-m3** |
| Dimensions | 384 | **1024** |
| Parameters | 33M | **568M** |
| VRAM | ~200MB | **~1.2GB** |
| Context | 512 tokens | **8192 tokens** |
| Query prefix | None (bug) | **"Represent this sentence for searching relevant passages: "** |
| Capabilities | Dense only | **Dense + Sparse + ColBERT (dense used)** |

**Key architectural change:** `embed_query()` now prepends a model-specific instruction prefix for query-document asymmetry. `embed_texts()` does NOT prepend (passages don't get prefix). This is critical for bge-family models — without it, retrieval quality degrades ~10-15%.

**File:** `src/airrag/index/embedder.py` — `_QUERY_INSTRUCTION_MODELS` dict maps model names to their query prefixes.

### 13.2 Chunking Strategy Upgrade

| Property | Before (V2) | After (V3) |
|----------|------------|------------|
| Library | semchunk | **LangChain RecursiveCharacterTextSplitter** |
| Counting | Character-based (`len(text)`) | **Token-based (tiktoken cl100k_base)** |
| Chunk size | 1500 chars (~375 tokens) | **512 tokens** |
| Overlap | 300 chars (dead code — semchunk ignored it) | **64 tokens (actually implemented)** |
| Min length | 100 chars | **50 tokens** |
| Separators | semchunk default | **`["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]`** |
| Metadata prefix | Embedded in chunk text (polluted vectors) | **Stored in Chunk fields only (not embedded)** |

**Bugs fixed by this upgrade:**
1. `chunk_overlap` was dead code — semchunk's `chunk()` doesn't accept an overlap parameter
2. Character counting meant chunks were 4x smaller than intended for token-based models
3. `[Page X | Chapter Y]` prefix was embedded alongside content, diluting semantic signal

**Dependencies changed:** `semchunk` → `langchain-text-splitters` + `tiktoken`

**File:** `src/airrag/ingest/chunker.py` — full rewrite using `RecursiveCharacterTextSplitter.from_tiktoken_encoder()`

### 13.3 Reranker Upgrade

| Property | Before (V2) | After (V3) |
|----------|------------|------------|
| Model | ms-marco-TinyBERT-L-2-v2 | **BAAI/bge-reranker-v2-m3** |
| Type | FlashRank (ONNX) | **CrossEncoder (sentence-transformers)** |
| Parameters | ~4MB | **568M (~560MB)** |
| VRAM | Negligible | **~1.2GB** |
| NDCG@10 | ~0.35 | **~0.60** |
| Fallback chain | FlashRank → NoOp | **CrossEncoder → FlashRank → NoOp** |

**The reranker is the last gate before LLM context injection.** A 25-point NDCG improvement means significantly fewer irrelevant chunks survive into the LLM context, directly reducing hallucination.

**File:** `src/airrag/retrieve/reranker.py` — `create_reranker()` factory with 3-tier fallback.

### 13.4 VRAM Budget (V3)

| Component | VRAM |
|-----------|------|
| BAAI/bge-m3 (embedding) | ~1.2GB |
| BAAI/bge-reranker-v2-m3 | ~1.2GB |
| Docling layout models | ~0.5GB |
| PyTorch overhead | ~0.3GB |
| **Total** | **~3.2GB** |
| **Available (RTX 4070)** | **8.2GB** |
| **Headroom** | **~5.0GB** |

### 13.5 Updated Technology Stack (V3)

```
┌─────────────────┬───────────────────────────────────────────────────────────┬────────────────────────────┐
│    Component    │                        Library                           │        Status              │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ Embedding       │ sentence-transformers + BAAI/bge-m3 (1024d)              │ Upgraded V3                │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ Chunking        │ LangChain RCTS + tiktoken (512 tokens, 64 overlap)       │ Upgraded V3                │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ Reranker        │ BAAI/bge-reranker-v2-m3 (CrossEncoder)                   │ Upgraded V3                │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ Vector Store    │ LanceDB (embedded)                                       │ Unchanged                  │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ BM25/FTS        │ LanceDB FTS (tantivy)                                    │ Unchanged                  │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ Query Expansion │ Custom regex stemming                                    │ Unchanged (P1 backlog)     │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ Memory Vectors  │ sqlite-vec                                               │ Unchanged                  │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ LLM Client      │ Direct OpenAI/Anthropic/Ollama SDK                       │ Unchanged                  │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ API             │ FastAPI                                                  │ Unchanged                  │
├─────────────────┼───────────────────────────────────────────────────────────┼────────────────────────────┤
│ UI              │ Gradio                                                   │ Unchanged                  │
└─────────────────┴───────────────────────────────────────────────────────────┴────────────────────────────┘
```

---

## 14. GPU-Accelerated Document Parsing (2026-03-10)

### Problem

With Docling's image/chart features disabled, the system was **text-only** — images, diagrams, and charts were silently dropped during parsing. Enabling these features on CPU took 35+ minutes for an 800-page document because Docling runs 5 deep learning models per page.

### Root Cause

The Docling parser had **zero GPU acceleration configured**:
- No `AcceleratorOptions` set (defaulted to CPU)
- No OCR engine specified (defaulted to slow auto-detection)
- No Flash Attention 2 enabled
- No batch processing configured
- Image features explicitly disabled to avoid the CPU slowdown

### Solution: Quality Levels + GPU Acceleration

Three configurable quality levels, all GPU-accelerated:

| Level | Features | Models Running | Estimated Speed (800pg) |
|-------|----------|---------------|------------------------|
| **fast** | Text + tables, no OCR | Layout + TableFormer | ~1-2 min |
| **standard** | + OCR (RapidOCR/ONNX) | Layout + TableFormer + RapidOCR | ~3-5 min |
| **full** | + image/chart descriptions | Layout + TableFormer + RapidOCR + PictureClassifier + PictureDescriber | ~5-10 min |

### GPU Acceleration Details

```python
AcceleratorOptions(
    device="auto",                    # Auto-detect: CUDA → MPS → CPU
    num_threads=8,                    # CPU threads for non-GPU ops
    cuda_use_flash_attention2=True,   # RTX 40-series optimization (if flash-attn installed)
)

RapidOcrOptions(
    backend="onnxruntime",            # Much faster than EasyOCR
    lang=["en"],
)
```

### Configuration

**TOML:**
```toml
[parser]
backend = "docling"
quality = "standard"    # "fast" | "standard" | "full"
```

**UI:** New "Parse Quality" dropdown (Docling only): Fast / Standard / Full

**API:** `POST /documents/upload` accepts `parser_quality` parameter

### Files Modified
- `src/airrag/config.py` — `ParserConfig.quality` field
- `src/airrag/ingest/parsers/docling_parser.py` — GPU acceleration, RapidOCR, quality levels
- `src/airrag/ingest/parser.py` — passes `quality` to Docling
- `src/airrag/index/indexer.py` — accepts `parser_quality` param
- `src/airrag/api/server.py` — `parser_quality` on upload endpoint
- `ui/app.py` — quality dropdown

### Image Handling in Full Mode

In `quality="full"`, Docling's built-in vision model generates text descriptions of images. These descriptions flow through the existing text pipeline:

```
PDF Image → Docling PictureDescriber → Text Description → Chunk (chunk_type="image") → Embed → LanceDB → Searchable
```

This means queries like "What was the diagram on ReLU?" can find the image's text description via semantic search. The description is generated locally (no API cost).

### Dependencies Required
- `rapidocr-onnxruntime>=1.0.0` — fast OCR engine (installed in openrag env)
- `flash-attn` — optional, ~20-30% speedup on transformer inference (not installed, gracefully skipped)

---

## 15. Audit Findings — Outstanding Issues (2026-03-10)

### Resolved by V3 Upgrade

| # | Issue | Resolution |
|---|-------|-----------|
| P1 #6 | Embedding model outdated + no query prefix | **Fixed** — bge-m3 + query instruction prefix |
| P1 #8 | Chunk overlap is dead code | **Fixed** — LangChain RCTS implements real overlap |
| P1 #9 | Character-counting tokenizer | **Fixed** — tiktoken token counting |
| P1 #10 | Reranker is weakest available | **Fixed** — bge-reranker-v2-m3 (NDCG ~0.60) |
| P2 #25 | Metadata prefix embedded with content | **Fixed** — stored in Chunk fields only |

### Still Outstanding

**P0 — Critical (must fix before deployment):**

| # | Issue | File | Status |
|---|-------|------|--------|
| 1 | Global mutable state (no concurrency safety) | server.py, ui/app.py | **FIXED** (Session 9 — ApplicationContext) |
| 2 | `_pending_chunks` shared state (parallel indexing corrupts data) | knowledge_store.py | **FIXED** (Session 9 — write locking) |
| 3 | `asyncio.run()` per message destroys event loop | ui/app.py | **FIXED** (Session 9 — persistent event loop) |
| 4 | No transaction boundaries in indexing | indexer.py | Open |
| 5 | SQLite no write locking | knowledge_store.py, state_store.py | **FIXED** (Session 9 — threading.Lock) |
| 6 | LanceDB `list_tables()` returns object not list | knowledge_store.py | **FIXED** (Session 10) |
| 7 | Custom chunker produces garbage chunks (16-char noise, 21K-char monsters, 37% page loss) | chunker.py | Open — **replace with Docling HybridChunker** |

**P1 — Significant (quality/reliability):**

| # | Issue | File | Status |
|---|-------|------|--------|
| 7 | Same embedding for all query variants (dense leg broken) | rag_search.py | Open |
| 11 | Streaming variant lacks self-reflection | engine.py | Open |
| 12 | FTS full rebuild per document | indexer.py | Open |
| 13 | Token estimation 1:4 ratio (tiktoken now available) | context.py | Open |
| 14 | No relevance threshold on retrieval | rag_search.py | Open |
| 15 | Document upload blocks event loop | server.py | Open |
| 16 | `search_hybrid()` dead code in KnowledgeStore | knowledge_store.py | Open |
| 17 | Cache O(N) full table scan | knowledge_store.py | Open |

**P2 — Operational:**

| # | Issue | File | Status |
|---|-------|------|--------|
| 18 | No observability (metrics, tracing) | Everywhere | Open |
| 19 | No auth/authz | server.py | Open |
| 20 | Fire-and-forget memory extraction | engine.py | Open |
| 21 | Vision detection broken ("o" in model) | client.py | Open |
| 22 | Anthropic streaming drops tool messages | client.py | Open |
| 23 | Local streaming is fake | client.py | Open |
| 28 | Dead code: LLMQueryRewriter, HybridQueryExpander, search_hybrid() | Various | Open |

---

## 16. VRAM Management — 8GB GPU Fixes (Session 8)

### Problem

CUDA OOM during embedding step on RTX 4070 8GB. Root causes:

1. **Duplicate reranker**: `rag_search` and `analyze_data` each created their own `RAGSearchPipeline`, each loading `BAAI/bge-reranker-v2-m3` CrossEncoder (~2.1GB each = 4.2GB total)
2. **Parser models not freed**: Docling's layout/OCR/table models stayed in VRAM after parsing, competing with embedder
3. **Oversized batches**: `EMBED_BATCH_SIZE=500` + `embed_texts(batch_size=128)` caused large VRAM spikes

### Solution

```
Fix 1: Shared RAGSearchPipeline
  - ui/app.py + api/server.py create ONE pipeline, pass to both tool creators
  - Savings: ~2.1GB (eliminated duplicate CrossEncoder)

Fix 2: GPU cache clearing in indexer.py
  - gc.collect() + torch.cuda.empty_cache() after parsing, before embedding
  - Frees Docling/Marker GPU models from VRAM
  - Savings: ~300MB-1GB

Fix 3: Reduced batch sizes
  - EMBED_BATCH_SIZE: 500 → 64
  - embed_texts default: 128 → 32
  - Reranker: added batch_size=32 for scoring
  - Savings: ~1.5-2.5GB peak reduction
```

### VRAM Budget (RTX 4070 8GB)

| Component | Size | Lifetime |
|-----------|------|----------|
| Embedder (bge-m3) | ~2.1GB | Session (always loaded) |
| Reranker (bge-reranker-v2-m3) | ~2.1GB | Session (single shared instance) |
| Embedding batch working memory | ~0.4GB | Per-batch (64 chunks × 32 encode) |
| **Total during query** | **~4.6GB** | Fits 8GB with headroom |
| Docling models (during parse only) | ~1GB | Freed before embedding |

### Real-World Pipeline Tests

`tests/test_pipeline_real.py` — 32 tests that catch VRAM and wiring bugs:
- Verifies shared pipeline wiring in UI and API code
- Tests real embedder/reranker VRAM usage fits 8GB
- Full parse→chunk→embed→store→search pipeline with real files
- Regression test for FTS index (BM25 bug)
- Config validation, parser imports, batch size assertions

---

## 17. LLM Tool Calling Requirements

### Minimum Model Size for Function Calling

| Model | Params | Tool Calling | Notes |
|-------|--------|-------------|-------|
| llama3.2:1b | 1B | BROKEN | Dumps raw tool definitions as response |
| deepseek-r1:1.5b | 1.5B | Not tested | Reasoning model, may not support tools |
| qwen3.5:4b | 4B | Expected OK | Smallest viable for tool use |
| qwen3.5:9b | 9B | Recommended | Good balance of quality + speed |
| qwen3-vl:8b | 8B | Vision + tools | Best for multimodal documents |

AirRAG requires proper JSON function calling — the agent's ReAct loop depends on structured tool calls. Models under ~3B parameters cannot reliably produce correct tool call JSON via Ollama's OpenAI-compatible endpoint.

---

## 18. Chunk Quality Audit — Critical Findings (Session 10, 2026-03-10)

### Diagnostic Results

After ingesting all 3 test documents (2,459 pages → 2,524 chunks), a chunk quality diagnostic revealed 5 systemic problems in the ingestion pipeline.

### Problem 1: Page Coverage Loss

Content is silently dropped — pages with no text after table/code extraction produce no chunks.

| Document | Pages | Pages Covered | % Lost |
|----------|------:|:---:|:---:|
| ML Book | 564 | 447 | 20.7% |
| Jane Eyre | 813 | 583 | 28.3% |
| testing.pdf | 1082 | 682 | 37.0% |

### Problem 2: Noise Chunks

`ChunkConfig.min_chunk_length = 50` exists in config but **the chunker never checks it**. The only gate is `_MIN_ELEMENT_CHARS = 30` for tables/code — text chunks have no minimum.

Examples: `## 234 Jane Eyre` (16 chars), `## 'Afterwards?'` (16 chars), `## 'What does He say? '` (23 chars).

Size distribution for Jane Eyre: 46 chunks under 100 chars (6.7%).

### Problem 3: Oversized Chunks

Tables and code blocks are extracted whole with NO maximum size enforcement. The LangChain splitter only runs on remaining text — structured elements bypass all size control.

- testing.pdf: max chunk = **21,459 chars** (~5,000 words)
- ML Book: 20 chunks over 5,000 chars
- testing.pdf: 25 chunks over 5,000 chars

Large chunks dilute embedding signal — a query about one topic matches a chunk covering 10 topics.

### Problem 4: Bad Chapter Detection

Docling sometimes identifies dialogue or random text fragments as headings. The chunker's `chapter_map` inherits these verbatim:

- `cup?'`
- `digression he proceeded—`
- `'I SHOULD KILL YOU — I AM KILLING YOU? Your`

### Problem 5: Text Buffer Concatenation Destroys Structure

`chunk_pages()` in `chunker.py` (lines 172-176) concatenates ALL remaining text across ALL pages into one giant string buffer, then runs LangChain RCTS on it. This:
- Destroys page boundaries (page attribution becomes approximate)
- Loses document structure that Docling extracted
- Is why Jane Eyre showed "0 chunks" for 800 pages straight — text accumulated in buffer, only chunked at the very end

### Root Cause: We Throw Away Docling's Structured Output

The real issue is architectural. Our `docling_parser.py` converts Docling's rich `DoclingDocument` (heading tree, typed elements, table structures, figure captions) into flat `ParsedPage(text, page_number, chapter)`. Then our custom chunker tries to reconstruct structure with regex — badly.

**Docling v2.77.0 provides two built-in chunkers that work on `DoclingDocument`:**

1. **HierarchicalChunker** — one chunk per element, with parent headings as metadata
2. **HybridChunker** — splits oversized chunks, merges undersized adjacent chunks, accepts user's embedding tokenizer for accurate sizing, `contextualize()` prepends full heading hierarchy

### Fix Plan

**Tier 1 — Replace Custom Chunker with Docling HybridChunker:**
```
BEFORE: Document → Docling → flatten to text → regex tables → concat → LangChain RCTS
AFTER:  Document → Docling → DoclingDocument → HybridChunker(tokenizer) → Chunks
```

This eliminates Problems 1-5 at their root:
- HybridChunker merges undersized chunks (fixes Problem 2)
- HybridChunker splits oversized chunks (fixes Problem 3)
- HybridChunker uses Docling's real heading tree (fixes Problem 4)
- No text concatenation — works on structured elements (fixes Problem 5)
- Structure-aware splitting doesn't lose content (fixes Problem 1)

**Tier 2 — Format-Specific Improvements:**
- Route CSV/XLSX through Docling's native parsers (not custom structured.py)
- Route DOCX through Docling (not python-docx dump-all-paragraphs)
- Split large tables by row groups (use existing `table_rows_per_chunk` config)

**Tier 3 — Production Polish:**
- Database connector (SQLAlchemy introspection)
- Chunk quality scoring at ingestion time
- Semantic chunking (embedding similarity boundaries)

### Updated Outstanding Issues

| # | Issue | Priority | Status |
|---|-------|----------|--------|
| P0-1 | Global mutable state | P0 | **FIXED** (Session 9 — ApplicationContext) |
| P0-2 | `_pending_chunks` race condition | P0 | **FIXED** (Session 9 — write locking) |
| P0-3 | `asyncio.run()` per message | P0 | **FIXED** (Session 9 — persistent event loop) |
| P0-5 | SQLite no write locking | P0 | **FIXED** (Session 9 — threading.Lock) |
| P0-6 | LanceDB `list_tables()` returns object, not list | P0 | **FIXED** (Session 10) |
| P0-7 | Custom chunker produces garbage (16-char, 21K-char, 37% page loss) | P0 | **Open** — replace with Docling HybridChunker |
| P0-4 | No transaction boundaries in indexing | P0 | Open |
| P1-7 | Same embedding for all query variants | P1 | Open |
| P1-11 | Streaming variant lacks self-reflection | P1 | Open |

---

## 19. Docling Full Format Support Reference (v2.77.0, March 2026)

### Supported Input Formats

**Documents:** PDF, DOCX, PPTX, XLSX, HTML/XHTML, CSV, Markdown, AsciiDoc, LaTeX
**Images:** PNG, JPEG, TIFF, BMP, WEBP
**Audio (ASR extra):** WAV, MP3, M4A, AAC, OGG, FLAC
**Video (ASR extra + ffmpeg):** MP4, AVI, MOV
**Specialized XML:** USPTO, JATS, XBRL
**Other:** WebVTT, METS/GBS, Docling JSON

### NOT Supported
- SQL databases (need custom connector)
- Legacy Office (DOC, PPT, XLS — only OOXML)
- Email (EML, MSG)
- EPUB
- Generic JSON/XML (we keep custom parsers for these)

### Chunking Capabilities
- **HierarchicalChunker** — one chunk per element, section heading metadata
- **HybridChunker** — token-aware splitting/merging, accepts embedding tokenizer, heading contextualization
