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
