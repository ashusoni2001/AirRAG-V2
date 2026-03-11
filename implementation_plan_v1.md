# AirRAG-V2: Implementation Plan v1

## Project Overview

**AirRAG-V2** extends the existing OpenRAG project into a conversational Agent + RAG system designed for enterprise integration. It supports multiple LLM backends (cloud and local), cross-session memory persistence, structured data analytics, and intelligent interactive clarification flows.

**Source Project:** `E:\ML_WORK\ML_WORK\OpenRAG`
**Target Project:** `A:\ML_WORK\ML_WORK\AirRag-v2`

---

## Table of Contents

1. [Requirements Summary](#1-requirements-summary)
2. [OpenRAG Assessment](#2-openrag-assessment)
3. [High-Level Architecture](#3-high-level-architecture)
4. [Core Components](#4-core-components)
   - 4.1 [LLM Provider Abstraction Layer](#41-llm-provider-abstraction-layer)
   - 4.2 [Conversation Engine](#42-conversation-engine)
   - 4.3 [Memory System](#43-memory-system)
   - 4.4 [Tool System](#44-tool-system)
   - 4.5 [Document Ingestion Pipeline](#45-document-ingestion-pipeline)
   - 4.6 [RAG Tool (Enhanced)](#46-rag-tool-enhanced)
   - 4.7 [Analytics Tool](#47-analytics-tool)
5. [Architecture Flows A & B](#5-architecture-flows-a--b)
6. [E-Commerce Deep-Research Flow Example](#6-e-commerce-deep-research-flow-example)
7. [Project Structure](#7-project-structure)
8. [Configuration Design](#8-configuration-design)
9. [API Design](#9-api-design)
10. [Database Schema](#10-database-schema)
11. [Build Phases](#11-build-phases)
12. [Reuse vs Build New](#12-reuse-vs-build-new)
13. [Critical Design Decisions & Trade-offs](#13-critical-design-decisions--trade-offs)
14. [Risks & Mitigations](#14-risks--mitigations)

---

## 1. Requirements Summary

### Architecture Flows

| Flow | LLM Source | Hosting | Key Feature |
|------|-----------|---------|-------------|
| **A** | Closed-source (OpenAI, Claude) | Cloud API | Full conversational agent + RAG + cross-session memory |
| **B-i** | Open-source (Llama, Mistral, etc.) | Cloud-hosted API (Modal, vLLM, Ollama remote) | Same as A, via OpenAI-compatible API |
| **B-ii** | Open-source GGUF | On-device (llama.cpp) | Existing OpenRAG flow + conversational agent + memory |

### Functional Requirements

1. **Conversational Agent** — Multi-turn dialogue with context retention within and across sessions
2. **Cross-Session Memory** — Remember user preferences, past decisions, entities across conversations
3. **Multi-Document RAG** — Index and retrieve from PDF, DOCX, Excel, CSV, Images, Markdown, HTML, TXT
4. **Analytical Reasoning** — Generate tables, markdown comparisons, aggregate structured data from Excel/CSV/PDF tables
5. **Interactive Clarification** — Ask follow-up questions with single/multi-select options before answering (deep-research pattern)
6. **Product Intelligence** — Pull relevant purchase links, images, structured product data from indexed catalogs
7. **Enterprise Filesystem Integration** — Operate against local/mounted filesystem document stores

---

## 2. OpenRAG Assessment

### What We Reuse (Strengths)

- **Hybrid Retrieval Pipeline** — BM25 + Dense + RRF fusion — proven 95% answer rate
- **SQLite-only storage** — Zero external dependencies, single-file deployment
- **Protocol-based design** — Pluggable components via Python Protocols (PEP 544)
- **Semantic caching** — Model-scoped, cosine similarity based
- **PDF/DOCX parsers** — Production-tested with chapter detection
- **Semchunk-based text splitting** — Sentence-boundary-aware
- **FastEmbed integration** — BAAI/bge-small-en-v1.5, 384-dim
- **FlashRank reranker** — 4MB ONNX model, 225ms latency
- **Query expansion** — Zero-cost keyword expansion matching LLM quality

### What OpenRAG Fundamentally Lacks

| Gap | Impact |
|-----|--------|
| No conversation management | Single-turn QA only, no follow-ups |
| No memory persistence | Each query is independent |
| No cloud LLM support | Only llama-cpp-python, no OpenAI/Claude |
| No Excel/Image/structured-data parsing | PDF/DOCX only |
| No agentic behavior | No tool use, no multi-step reasoning |
| No interactive clarification | Cannot ask before answering |
| No multi-tenancy or auth | Single-user, single-machine |
| SQLite write concurrency | One writer at a time |
| Tables linearized to text | Row/column relationships lost |

### Reuse Ratio

**~40% reuse from OpenRAG, ~60% new code.**

---

## 3. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        AirRAG-V2 System                            │
│                                                                     │
│  ┌───────────────┐    ┌──────────────────────────────────────────┐  │
│  │   Interface    │    │           Conversation Engine            │  │
│  │   Layer        │    │                                          │  │
│  │ ┌───────────┐  │    │  ┌─────────┐  ┌──────────┐  ┌────────┐ │  │
│  │ │ REST API  │──┼────┼─▶│ Session │  │ Turn     │  │ Memory │ │  │
│  │ │ (FastAPI) │  │    │  │ Manager │  │ Planner  │  │ Store  │ │  │
│  │ └───────────┘  │    │  └────┬────┘  └─────┬────┘  └───┬────┘ │  │
│  │ ┌───────────┐  │    │       │             │            │      │  │
│  │ │ WebSocket │──┼────┼───────┘             │            │      │  │
│  │ │ (Stream)  │  │    │                     ▼            │      │  │
│  │ └───────────┘  │    │            ┌────────────────┐    │      │  │
│  │ ┌───────────┐  │    │            │  Agent Router  │◀───┘      │  │
│  │ │ Gradio UI │──┼────┼───────────▶│  (Orchestrator)│           │  │
│  │ └───────────┘  │    │            └───────┬────────┘           │  │
│  └───────────────┘    │                    │                     │  │
│                        │         ┌─────────┼──────────┐         │  │
│                        │         ▼         ▼          ▼         │  │
│                        │    ┌────────┐ ┌────────┐ ┌──────────┐  │  │
│                        │    │  RAG   │ │Analyst │ │ Clarify  │  │  │
│                        │    │  Tool  │ │  Tool  │ │   Tool   │  │  │
│                        │    └───┬────┘ └───┬────┘ └────┬─────┘  │  │
│                        └────────┼──────────┼───────────┼────────┘  │
│                                 │          │           │            │
│  ┌──────────────────────────────┼──────────┼───────────┼────────┐  │
│  │              LLM Provider Abstraction Layer                   │  │
│  │                                                               │  │
│  │  ┌──────────┐  ┌──────────┐  ┌───────────┐  ┌─────────────┐ │  │
│  │  │ OpenAI   │  │ Claude   │  │ Modal /   │  │ Local GGUF  │ │  │
│  │  │ Provider │  │ Provider │  │ vLLM API  │  │ (llama.cpp) │ │  │
│  │  └──────────┘  └──────────┘  └───────────┘  └─────────────┘ │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                   Data & Storage Layer                         │  │
│  │                                                               │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐  │  │
│  │  │ Document │  │ Vector   │  │ Memory   │  │ Session     │  │  │
│  │  │ Store    │  │ Index    │  │ Store    │  │ Store       │  │  │
│  │  │ (SQLite) │  │(sqlite-  │  │ (SQLite) │  │ (SQLite)    │  │  │
│  │  │          │  │ vec)     │  │          │  │             │  │  │
│  │  └──────────┘  └──────────┘  └──────────┘  └─────────────┘  │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                 Document Ingestion Pipeline                    │  │
│  │                                                               │  │
│  │  PDF │ DOCX │ Excel │ CSV │ Images │ Markdown │ HTML │ TXT   │  │
│  │       ▼         ▼        ▼       ▼        ▼       ▼          │  │
│  │  ┌──────────────────────────────────────────────────────┐     │  │
│  │  │  Unified Parser → Chunker → Embedder → Index Store  │     │  │
│  │  └──────────────────────────────────────────────────────┘     │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Core Components

### 4.1 LLM Provider Abstraction Layer

**This is the most critical foundation piece. Every downstream component depends on it.**

#### Protocol Definition

```python
# src/airrag/llm/base.py

from typing import Protocol, AsyncIterator
from dataclasses import dataclass, field

@dataclass
class LLMMessage:
    role: str          # "system" | "user" | "assistant" | "tool"
    content: str
    tool_calls: list = field(default_factory=list)
    tool_call_id: str | None = None

@dataclass
class LLMResponse:
    content: str
    tool_calls: list       # For agentic tool use
    usage: dict            # Token counts
    finish_reason: str     # "stop" | "tool_use" | "length"

class LLMProvider(Protocol):
    """Unified interface — ALL LLM backends implement this."""

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> LLMResponse: ...

    async def chat_stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]: ...

    @property
    def supports_tool_use(self) -> bool: ...

    @property
    def supports_vision(self) -> bool: ...

    @property
    def model_id(self) -> str: ...

    @property
    def context_window(self) -> int: ...
```

#### Provider Implementations

| Provider | Class | Tool Use | Vision | Context Window |
|----------|-------|----------|--------|----------------|
| OpenAI | `OpenAIProvider` | Yes (native) | Yes (GPT-4o) | 128K |
| Claude | `ClaudeProvider` | Yes (native) | Yes | 200K |
| OpenAI-Compatible API (Modal/vLLM/Ollama) | `OpenAICompatProvider` | Depends on model | Depends on model | Varies |
| Local GGUF | `LlamaCppProvider` | Simulated via JSON-mode prompting | No | 2K–8K |

#### Provider Factory

```python
# src/airrag/llm/factory.py

def create_provider(config: AirRAGConfig) -> LLMProvider:
    match config.llm.provider:
        case "openai":
            return OpenAIProvider(config.llm.openai)
        case "claude":
            return ClaudeProvider(config.llm.claude)
        case "openai_compat":
            return OpenAICompatProvider(config.llm.openai_compat)
        case "local":
            return LlamaCppProvider(config.llm.local)
        case _:
            raise ValueError(f"Unknown provider: {config.llm.provider}")
```

**Design rationale:** The conversation engine, agent loop, memory extraction, and all tools talk to ONE interface. Swapping providers is a config change, not a code change.

---

### 4.2 Conversation Engine

```
┌──────────────────────────────────────────────────────┐
│                 Conversation Engine                    │
│                                                        │
│  User Message                                          │
│       │                                                │
│       ▼                                                │
│  ┌──────────────┐     ┌─────────────────────┐         │
│  │ Session      │────▶│ Load conversation   │         │
│  │ Manager      │     │ history + memory     │         │
│  └──────┬───────┘     └─────────────────────┘         │
│         │                                              │
│         ▼                                              │
│  ┌──────────────┐                                      │
│  │ Context      │  Assembles:                          │
│  │ Assembler    │  • System prompt                     │
│  │              │  • Memory summary (cross-session)    │
│  │              │  • Conversation history (in-session)  │
│  │              │  • Current user message               │
│  └──────┬───────┘                                      │
│         │                                              │
│         ▼                                              │
│  ┌──────────────┐                                      │
│  │ Turn Planner │  Decides:                            │
│  │ (Agent Loop) │  • Direct answer (no tools needed)   │
│  │              │  • RAG retrieval needed               │
│  │              │  • Clarification needed               │
│  │              │  • Analysis needed                    │
│  │              │  • Multi-step plan                    │
│  └──────┬───────┘                                      │
│         │                                              │
│         ▼                                              │
│  ┌──────────────┐     ┌──────────────────────┐        │
│  │ Tool         │────▶│ Execute tool(s)      │        │
│  │ Executor     │◀────│ Collect results      │        │
│  │ (ReAct Loop) │     │ Feed back to LLM     │        │
│  └──────┬───────┘     └──────────────────────┘        │
│         │                                              │
│         ▼                                              │
│  ┌──────────────┐                                      │
│  │ Response     │  • Stream to client                  │
│  │ Finalizer    │  • Persist to session history         │
│  │              │  • Extract memory-worthy facts        │
│  │              │  • Update memory store                │
│  └──────────────┘                                      │
└──────────────────────────────────────────────────────┘
```

#### ReAct Agent Loop (Core Logic)

The LLM itself decides what to do. We do NOT hard-code routing logic.

```python
# src/airrag/conversation/engine.py

async def run_turn(
    session: Session,
    user_message: str,
    provider: LLMProvider,
    tools: list[Tool],
    memory_store: MemoryStore,
) -> AsyncIterator[TurnEvent]:
    """Execute one conversational turn with agentic tool use."""

    # 1. Load relevant cross-session memories
    memories = await memory_store.retrieve_relevant(
        user_id=session.user_id,
        query=user_message,
        top_k=5,
    )

    # 2. Build message list
    messages = build_context(
        system_prompt=SYSTEM_PROMPT,
        memories=memories,
        history=session.recent_turns(max=50),
        user_message=user_message,
    )

    # 3. Tool definitions for the LLM
    tool_defs = [t.definition.to_dict() for t in tools] if provider.supports_tool_use else None

    # 4. ReAct loop
    max_iterations = 10
    for _ in range(max_iterations):
        response = await provider.chat(messages, tools=tool_defs)

        if response.finish_reason == "tool_use":
            # Execute each tool call
            for tool_call in response.tool_calls:
                tool = find_tool(tools, tool_call.name)
                result = await tool.execute(**tool_call.arguments)

                # Special handling: clarify tool pauses for user input
                if tool_call.name == "clarify":
                    yield ClarificationEvent(result)
                    user_selection = yield  # Wait for user response
                    result = user_selection

                messages.append(assistant_message(response))
                messages.append(tool_result_message(tool_call.id, result))
        else:
            # Final response — stream to client
            yield ResponseEvent(response.content)
            break

    # 5. Persist turn to session
    await session.add_turn("user", user_message)
    await session.add_turn("assistant", response.content)

    # 6. Extract and store memories (async, non-blocking)
    await extract_and_store_memories(
        provider, session, user_message, response.content, memory_store
    )
```

---

### 4.3 Memory System (Cross-Session Persistence)

#### Three Memory Layers

```
┌──────────────────────────────────────────────────┐
│                  Memory Architecture              │
│                                                    │
│  Layer 1: Working Memory (In-Session)              │
│  ┌──────────────────────────────────────────────┐ │
│  │ Current conversation messages (full history)  │ │
│  │ Managed by: Context window budget             │ │
│  │ Storage: In-memory list                       │ │
│  │ Lifespan: Single session                      │ │
│  └──────────────────────────────────────────────┘ │
│                                                    │
│  Layer 2: Session Memory (Per-Session, Persistent) │
│  ┌──────────────────────────────────────────────┐ │
│  │ Complete conversation turns stored in DB      │ │
│  │ Enables: Resume previous conversations       │ │
│  │ Storage: sessions table + turns table         │ │
│  │ Lifespan: Until user deletes                  │ │
│  └──────────────────────────────────────────────┘ │
│                                                    │
│  Layer 3: Long-Term Memory (Cross-Session)         │
│  ┌──────────────────────────────────────────────┐ │
│  │ Extracted facts, preferences, entities        │ │
│  │ Enables: "You mentioned last week you prefer  │ │
│  │          budget laptops under $500"            │ │
│  │ Storage: memories table (embedded + FTS)      │ │
│  │ Extraction: LLM-driven after each turn        │ │
│  │ Retrieval: Semantic search on user query       │ │
│  │ Lifespan: Persistent until contradicted        │ │
│  └──────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────┘
```

#### Memory Extraction Prompt

```
Given this conversation turn, extract any facts worth remembering
for future conversations. Output JSON array of memories:
[{"fact": "...", "category": "preference|entity|decision|context",
  "confidence": 0.0-1.0}]

Only extract DURABLE facts (preferences, decisions, stated constraints).
Do NOT extract ephemeral details (greetings, acknowledgments).
Return [] if nothing worth remembering.
```

#### Memory Retrieval at Conversation Start

```python
async def load_relevant_memories(user_id: str, query: str, top_k: int = 5):
    # Embed the current query
    query_vec = embedder.embed(query)
    # Search memory store for semantically relevant past memories
    memories = memory_store.search(user_id, query_vec, top_k)
    # Format as system prompt addition
    return format_memories_for_context(memories)
```

#### Memory Conflict Resolution

When a new memory contradicts an existing one (e.g., user changes preference), the new memory replaces the old. Detection is done via:
1. Semantic similarity > 0.9 between new and existing memory
2. Same `category` classification
3. LLM confirmation if ambiguous

---

### 4.4 Tool System (Agent Capabilities)

#### Tool Protocol

```python
# src/airrag/tools/base.py

@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict          # JSON Schema

class Tool(Protocol):
    @property
    def definition(self) -> ToolDefinition: ...
    async def execute(self, **kwargs) -> str: ...
```

#### Available Tools

| Tool | Purpose | When Used |
|------|---------|-----------|
| `rag_search` | Search indexed documents | Any factual question about ingested data |
| `analyze_data` | Structured data analysis (tables, aggregation) | "Compare these products", "What's the average..." |
| `clarify` | Ask user for more info, present options | Ambiguous queries, multi-choice scenarios |
| `generate_table` | Format data as markdown table | Comparison queries, structured output |
| `get_product_info` | Retrieve product details + images + links | E-commerce product queries |
| `web_search` | (Optional) External search | When indexed data is insufficient |
| `memory_search` | Search user's past interactions | Context from previous sessions |

#### Clarify Tool (Deep-Research Pattern)

```python
class ClarifyTool(Tool):
    """Present options/questions to user and wait for response."""

    definition = ToolDefinition(
        name="clarify",
        description="Ask the user clarifying questions before answering. "
                    "Use when the query is ambiguous or would benefit from "
                    "understanding user's specific needs, use case, or preferences.",
        parameters={
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Context/explanation before the options"
                },
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "options": {
                                "type": "array",
                                "items": {"type": "string"}
                            },
                            "selection_type": {
                                "type": "string",
                                "enum": ["single", "multi", "free_text"]
                            }
                        }
                    }
                }
            }
        }
    )
```

When the LLM calls this tool, the system pauses execution, renders the options in the UI, waits for user selection, then feeds the selection back into the agent loop.

---

### 4.5 Document Ingestion Pipeline (Extended)

```
                    ┌─────────────────────┐
                    │   File Upload/Path   │
                    └─────────┬───────────┘
                              │
                    ┌─────────▼───────────┐
                    │   Format Detector    │
                    │   (extension +       │
                    │    magic bytes)      │
                    └─────────┬───────────┘
                              │
          ┌───────┬───────┬───┴───┬────────┬───────┬───────┐
          ▼       ▼       ▼       ▼        ▼       ▼       ▼
       ┌─────┐┌─────┐┌──────┐┌──────┐┌───────┐┌─────┐┌─────┐
       │ PDF ││DOCX ││Excel ││Image ││  CSV  ││ MD  ││HTML │
       │Parse││Parse││Parse ││ OCR/ ││Parse  ││Parse││Parse│
       │     ││     ││      ││Vision││       ││     ││     │
       └──┬──┘└──┬──┘└──┬───┘└──┬───┘└───┬───┘└──┬──┘└──┬──┘
          │      │      │       │        │       │      │
          └──────┴──────┴───┬───┴────────┴───────┴──────┘
                            │
                  ┌─────────▼──────────┐
                  │ Structured Data    │
                  │ Normalizer         │
                  │                    │
                  │ Text → TextChunks  │
                  │ Tables → TableChunks│
                  │ Images → ImageChunks│
                  └─────────┬──────────┘
                            │
                  ┌─────────▼──────────┐
                  │ Chunker            │
                  │ (type-aware)       │
                  │                    │
                  │ Text: semchunk     │
                  │ Tables: row-groups │
                  │ Images: description│
                  └─────────┬──────────┘
                            │
                  ┌─────────▼──────────┐
                  │ Embedder           │
                  │ + Metadata Store   │
                  └────────────────────┘
```

#### Supported Formats

| Format | Parser | Library | Notes |
|--------|--------|---------|-------|
| PDF | `pdf.py` | pdfplumber | Ported from OpenRAG, chapter detection |
| DOCX | `docx.py` | python-docx | Ported from OpenRAG |
| Excel (.xlsx, .xls) | `excel.py` | openpyxl | **New** — preserves table structure |
| CSV | `excel.py` | csv stdlib | **New** — auto-detect delimiter |
| Images (.png, .jpg, .webp) | `image.py` | Vision LLM or pytesseract | **New** — cloud: vision API, local: OCR fallback |
| Markdown | `markdown.py` | markdown-it-py | **New** |
| HTML | `html.py` | beautifulsoup4 | **New** — strip tags, keep structure |
| TXT | Direct read | — | **New** — trivial |

#### Table-Aware Chunking (Critical for Analytics)

Tables are NOT linearized to plain text. They preserve structure:

```python
@dataclass
class TableChunk:
    """Preserves tabular structure for analytical queries."""
    headers: list[str]
    rows: list[list[str]]
    source_sheet: str
    source_file: str
    row_range: tuple[int, int]   # e.g., rows 1-50

    def to_text_for_embedding(self) -> str:
        """Markdown table representation for embedding."""
        header_line = " | ".join(self.headers)
        separator = " | ".join(["---"] * len(self.headers))
        rows_text = "\n".join(" | ".join(row) for row in self.rows)
        return f"[Table from {self.source_file}, sheet: {self.source_sheet}, "
               f"rows {self.row_range[0]}-{self.row_range[1]}]\n"
               f"{header_line}\n{separator}\n{rows_text}"

    def to_structured(self) -> dict:
        """Original structure preserved for analysis tool."""
        return {
            "headers": self.headers,
            "rows": self.rows,
            "source": f"{self.source_file}:{self.source_sheet}",
            "row_range": self.row_range,
        }
```

#### Image Handling Strategy

| LLM Provider | Method | Quality |
|-------------|--------|---------|
| OpenAI (GPT-4o) | Send image via vision API → get description | High |
| Claude | Send image via vision API → get description | High |
| Cloud OSS (with vision) | Same as above | Varies |
| Local GGUF (no vision) | pytesseract OCR → text extraction | Low (text only) |

---

### 4.6 RAG Tool (Enhanced)

```python
class RAGSearchTool(Tool):
    """Enhanced retrieval with document filtering and multi-query."""

    definition = ToolDefinition(
        name="rag_search",
        description="Search the knowledge base for information relevant to a query. "
                    "Returns text chunks with source, page, and relevance scores.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "document_filter": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional: filter by document names"
                },
                "top_k": {"type": "integer", "default": 5},
                "include_tables": {"type": "boolean", "default": True}
            }
        }
    )

    async def execute(self, query: str, **kwargs) -> str:
        # 1. Query expansion (keyword or LLM-based)
        # 2. Hybrid retrieval (BM25 + Dense + RRF) — reused from OpenRAG
        # 3. Rerank (FlashRank or cross-encoder)
        # 4. Return formatted chunks with metadata + source citations
        ...
```

**Enhancements over OpenRAG retriever:**
- Per-document filtering (scoped search)
- Table-aware retrieval (TableChunks returned with structure intact)
- Source citation metadata in results
- Configurable top_k per tool call

---

### 4.7 Analytics Tool

```python
class AnalyzeDataTool(Tool):
    """Structured data analysis — tables, comparisons, aggregations."""

    definition = ToolDefinition(
        name="analyze_data",
        description="Analyze structured data from indexed documents. "
                    "Can compare, aggregate, filter, and summarize tabular data. "
                    "Outputs markdown tables, summaries, or statistics.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "data_sources": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "output_format": {
                    "type": "string",
                    "enum": ["table", "summary", "comparison", "statistics"]
                }
            }
        }
    )
```

**Analytics pipeline:**
1. RAG retrieves relevant TableChunks (structured, not flattened)
2. AnalyzeData tool receives structured data
3. For numeric operations (sum, avg, count, etc.) — use Python's pandas, NOT the LLM
4. LLM formats results into markdown tables/comparisons/summaries
5. Prevents LLM hallucination on math by delegating computation to code

---

## 5. Architecture Flows A & B

```
                    ┌─────────────────────────┐
                    │     airrag.toml          │
                    │                          │
                    │  [llm]                   │
                    │  provider = "claude"     │  ◄── Config drives everything
                    │  # OR "openai"           │
                    │  # OR "openai_compat"    │
                    │  # OR "local"            │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │   ProviderFactory         │
                    │                          │
                    │   match config.provider: │
                    │     "openai" → OpenAI()  │
                    │     "claude" → Claude()  │
                    │     "openai_compat" →    │
                    │        OpenAICompat()    │
                    │     "local" → LlamaCpp() │
                    └──────────────────────────┘
```

### Flow A: Cloud-Based (OpenAI / Claude)

- Native tool use (function calling) — reliable agent behavior
- Vision support (images analyzed directly by the model)
- Large context windows (128K–200K) — more history, fewer summaries
- Memory extraction done by the same LLM — high quality
- No local model loading — minimal RAM usage
- Streaming via SSE

### Flow B-i: Cloud-Hosted Open-Source (Modal / vLLM / Ollama Remote)

- OpenAI-compatible API via `base_url` override
- Tool use IF the model supports it (Llama-3.1-70B+ does)
- Same conversation engine — just different `base_url` in config
- Same memory system
- Cost-effective for high-volume usage

### Flow B-ii: On-Device Local GGUF

- llama-cpp-python backend (reused from OpenRAG)
- Tool use simulated via structured JSON-mode prompting
- Smaller context window (2K–8K) — aggressive context management required
- Memory extraction uses a lighter prompt to fit context budget
- Vision not supported — OCR fallback for images
- Zero network dependency — air-gapped deployment

### Key Insight

The conversation engine and agent loop are **identical** across all three flows. Only the `LLMProvider` implementation changes. This is why the provider abstraction is the foundational piece.

---

## 6. E-Commerce Deep-Research Flow Example

This demonstrates how the ReAct agent loop naturally handles complex interactive queries without any domain-specific hard-coding.

```
User: "My budget is $800, I'm confused between MacBook Air M2,
       ThinkPad X1 Carbon, and Dell XPS 13"

─── Agent Loop Iteration 1 ───

LLM thinks: User is comparing 3 products with a budget constraint.
            I need product data first, then should clarify use case.

LLM calls tools (parallel):
  → rag_search("MacBook Air M2 specifications price features")
  → rag_search("ThinkPad X1 Carbon specifications price features")
  → rag_search("Dell XPS 13 specifications price features")

Results returned with product specs, prices, images, links.

─── Agent Loop Iteration 2 ───

LLM thinks: I have the data. Before recommending, I should understand
            the user's use case. Let me present a comparison and ask.

LLM calls tool:
  → clarify(
      message: "Here's a quick comparison to help narrow things down:

      | Feature | MacBook Air M2 | ThinkPad X1 | Dell XPS 13 |
      |---------|---------------|-------------|-------------|
      | Price   | $799          | $849        | $749        |
      | Weight  | 2.7 lbs       | 2.48 lbs    | 2.59 lbs    |
      | Battery | 18 hrs        | 15 hrs      | 13 hrs      |
      | RAM     | 8 GB          | 16 GB       | 8 GB        |

      To give you the best recommendation, I have a couple questions:",

      questions: [
        {
          question: "What will you primarily use this laptop for?",
          options: ["Software Development", "Content Creation/Video",
                    "General Office/Browsing", "Data Science/ML"],
          selection_type: "multi"
        },
        {
          question: "How important is Linux compatibility?",
          options: ["Essential", "Nice to have", "Don't care"],
          selection_type: "single"
        }
      ]
    )

── UI renders interactive options, user selects ──

User selects: "Software Development" + "Essential (Linux)"

─── Agent Loop Iteration 3 ───

LLM thinks: Developer who needs Linux. ThinkPad X1 is the clear winner.
            Let me get detailed specs and purchase link.

LLM calls:
  → rag_search("ThinkPad X1 Carbon developer Linux compatibility")
  → get_product_info("ThinkPad X1 Carbon", include_links=True)

─── Agent Loop Iteration 4 ───

LLM generates final response:
  "Based on your needs as a developer who requires Linux, the **ThinkPad X1
   Carbon** is your best bet despite being $49 over budget. Here's why:

   - Best-in-class Linux support (certified by Canonical)
   - 16 GB RAM (vs 8 GB on others — critical for dev workloads)
   - Legendary keyboard for long coding sessions

   [Image: ThinkPad X1 Carbon]
   [Buy: $849 at Lenovo.com](link)
   [Buy: $819 at Amazon](link)

   The MacBook Air is excellent but macOS may not fit your Linux requirement.
   The Dell XPS 13 has known Linux driver issues with the latest model."
```

**No special "e-commerce mode" is needed.** The LLM's reasoning + clarify tool + RAG search compose together naturally via the ReAct loop.

---

## 7. Project Structure

```
AirRag-v2/
├── src/airrag/
│   ├── __init__.py
│   ├── config.py                    # TOML config management
│   ├── types.py                     # Core data types
│   │
│   ├── llm/                         # LLM Provider Layer
│   │   ├── __init__.py
│   │   ├── base.py                  # LLMProvider protocol + LLMMessage + LLMResponse
│   │   ├── openai_provider.py       # OpenAI (GPT-4o, o1, etc.)
│   │   ├── claude_provider.py       # Anthropic Claude
│   │   ├── openai_compat_provider.py # Modal, vLLM, Ollama
│   │   ├── llamacpp_provider.py     # Local GGUF (ported from OpenRAG)
│   │   └── factory.py              # Provider selection from config
│   │
│   ├── conversation/                # Conversation Engine
│   │   ├── __init__.py
│   │   ├── session.py               # Session management (CRUD)
│   │   ├── engine.py                # Agent loop (ReAct orchestrator)
│   │   ├── context.py               # Context window management & assembly
│   │   └── memory.py                # Cross-session memory extraction & retrieval
│   │
│   ├── tools/                       # Agent Tools
│   │   ├── __init__.py
│   │   ├── base.py                  # Tool protocol + ToolDefinition
│   │   ├── rag_search.py            # RAG retrieval tool
│   │   ├── analyze.py               # Data analysis tool
│   │   ├── clarify.py               # Interactive clarification
│   │   ├── product_info.py          # Product details + links + images
│   │   ├── memory_search.py         # Search past conversations
│   │   └── registry.py              # Tool registration & lookup
│   │
│   ├── ingest/                      # Document Processing (extended)
│   │   ├── __init__.py
│   │   ├── detector.py              # Format detection (extension + magic bytes)
│   │   ├── parsers/
│   │   │   ├── __init__.py
│   │   │   ├── pdf.py               # PDF parser (ported from OpenRAG)
│   │   │   ├── docx.py              # DOCX parser (ported from OpenRAG)
│   │   │   ├── excel.py             # Excel/CSV → TableChunks (NEW)
│   │   │   ├── image.py             # Image → description via vision/OCR (NEW)
│   │   │   ├── markdown.py          # Markdown parser (NEW)
│   │   │   ├── html.py              # HTML → clean text (NEW)
│   │   │   └── text.py              # Plain text (NEW)
│   │   ├── chunker.py               # Type-aware chunking (text vs table vs image)
│   │   └── normalizer.py            # Unified output format
│   │
│   ├── index/                       # Indexing (ported from OpenRAG)
│   │   ├── __init__.py
│   │   ├── embedder.py              # FastEmbed wrapper
│   │   └── indexer.py               # Orchestrates ingest → embed → store
│   │
│   ├── retrieve/                    # Retrieval (ported from OpenRAG)
│   │   ├── __init__.py
│   │   ├── retriever.py             # HybridRetriever (BM25 + Dense + RRF)
│   │   ├── reranker.py              # FlashRank
│   │   └── query_expander.py        # Keyword & LLM expansion
│   │
│   ├── store/                       # Storage Layer
│   │   ├── __init__.py
│   │   ├── document_store.py        # Documents + chunks + vectors (ported + extended)
│   │   ├── session_store.py         # Conversation sessions + turns (NEW)
│   │   └── memory_store.py          # Long-term memory with embedding search (NEW)
│   │
│   └── api/                         # Interface Layer
│       ├── __init__.py
│       ├── server.py                # FastAPI app setup
│       ├── routes/
│       │   ├── __init__.py
│       │   ├── chat.py              # POST /chat, WS /chat/stream
│       │   ├── sessions.py          # CRUD /sessions
│       │   ├── documents.py         # Upload/manage documents
│       │   └── health.py            # System health + model info
│       └── schemas.py               # Pydantic request/response models
│
├── ui/
│   └── gradio_app.py               # Gradio UI (redesigned for chat)
│
├── scripts/
│   ├── download_model.py            # Model downloader (ported from OpenRAG)
│   └── migrate_openrag.py           # Migration tool for existing OpenRAG data
│
├── airrag.toml                      # Runtime configuration
├── pyproject.toml                   # Package definition + dependencies
├── tests/
│   ├── unit/
│   │   ├── test_providers.py
│   │   ├── test_conversation.py
│   │   ├── test_memory.py
│   │   ├── test_tools.py
│   │   └── test_parsers.py
│   ├── integration/
│   │   ├── test_agent_loop.py
│   │   ├── test_rag_pipeline.py
│   │   └── test_e2e_chat.py
│   └── fixtures/
│       ├── sample.pdf
│       ├── sample.xlsx
│       └── sample_image.png
├── models/                          # Local GGUF models (gitignored)
└── data/                            # Runtime databases (gitignored)
```

---

## 8. Configuration Design

```toml
# airrag.toml

# ─── LLM Provider ───────────────────────────────────────────────

[llm]
provider = "claude"                    # "openai" | "claude" | "openai_compat" | "local"

[llm.openai]
api_key_env = "OPENAI_API_KEY"         # Read from env var — NEVER store keys in config
model = "gpt-4o"
max_tokens = 4096
temperature = 0.1

[llm.claude]
api_key_env = "ANTHROPIC_API_KEY"
model = "claude-sonnet-4-6"
max_tokens = 4096
temperature = 0.1

[llm.openai_compat]
base_url = "https://your-endpoint.modal.run/v1"
api_key_env = "MODAL_API_KEY"
model = "meta-llama/Llama-3.1-70B-Instruct"
max_tokens = 4096
temperature = 0.1
supports_tool_use = true
supports_vision = false

[llm.local]
model_path = "models/llama-3.2-3b-instruct-Q4_K_M.gguf"
n_ctx = 4096
n_threads = 4
n_threads_batch = 4
n_gpu_layers = 99                      # 99 = all layers on GPU
max_gen_tokens = 1024
temperature = 0.1
top_p = 0.9
flash_attn = false

# ─── Embedder ────────────────────────────────────────────────────

[embedder]
model_name = "BAAI/bge-small-en-v1.5"
cache_dir = ".cache/embeddings"

# ─── Retrieval ───────────────────────────────────────────────────

[retriever]
bm25_top_k = 50
dense_top_k = 50
rrf_k = 60
rerank_top_k = 15
final_top_k = 5

[reranker]
enabled = true
model_name = "ms-marco-TinyBERT-L-2-v2"

[query_expansion]
enabled = true
max_variants = 2
mode = "keyword"                       # "keyword" (fast) or "llm" (quality)

# ─── Chunking ────────────────────────────────────────────────────

[chunk]
chunk_size = 1500
chunk_overlap = 300
min_chunk_length = 100
table_rows_per_chunk = 50              # For Excel/CSV table chunking

# ─── Conversation & Memory ───────────────────────────────────────

[conversation]
max_history_turns = 50                 # Turns to keep in context window
summary_after_turns = 20               # Summarize older turns to save context
system_prompt = ""                     # Custom system prompt (empty = use default)

[memory]
enabled = true
max_memories_per_user = 10000
similarity_threshold = 0.85            # For memory retrieval
extraction_enabled = true              # Auto-extract memories after each turn
memories_in_context = 5                # Max memories injected into context

# ─── Cache ────────────────────────────────────────────────────────

[cache]
enabled = true
similarity_threshold = 0.92
max_entries = 10000

# ─── Storage ──────────────────────────────────────────────────────

[storage]
documents_db = "data/documents.db"
sessions_db = "data/sessions.db"
memories_db = "data/memories.db"

# ─── API Server ───────────────────────────────────────────────────

[api]
host = "0.0.0.0"
port = 8000
cors_origins = ["*"]
```

---

## 9. API Design

### Endpoints

```
POST   /api/v1/chat                       # Send message, get response
WS     /api/v1/chat/stream                # WebSocket for streaming responses
POST   /api/v1/chat/{session_id}/clarify  # Respond to clarification request

GET    /api/v1/sessions                    # List user sessions
POST   /api/v1/sessions                    # Create new session
GET    /api/v1/sessions/{id}               # Get session with history
DELETE /api/v1/sessions/{id}               # Delete session

POST   /api/v1/documents/upload            # Upload & ingest document
GET    /api/v1/documents                   # List indexed documents
DELETE /api/v1/documents/{id}              # Remove document from index

GET    /api/v1/health                      # System health + loaded model info
POST   /api/v1/config/provider             # Switch LLM provider at runtime
```

### Chat Request / Response

```json
// POST /api/v1/chat
// Request:
{
    "session_id": "sess_abc123",       // null = create new session
    "message": "Compare MacBook Air and ThinkPad X1",
    "user_id": "user_001"
}

// Response (type: message):
{
    "session_id": "sess_abc123",
    "response": {
        "type": "message",
        "content": "Here's a detailed comparison...",
        "tables": [
            {
                "headers": ["Feature", "MacBook Air", "ThinkPad X1"],
                "rows": [["Price", "$799", "$849"], ...]
            }
        ],
        "product_cards": [
            {
                "name": "MacBook Air M2",
                "image_url": "/documents/catalog/macbook-air.png",
                "price": "$799",
                "buy_links": [{"store": "Apple", "url": "..."}]
            }
        ],
        "sources": [
            {"document": "catalog.pdf", "page": 42, "relevance": 0.94}
        ]
    }
}

// Response (type: clarification):
{
    "session_id": "sess_abc123",
    "response": {
        "type": "clarification",
        "content": "To give you the best recommendation...",
        "clarification": {
            "clarification_id": "clar_xyz789",
            "message": "Here's a quick comparison table...",
            "questions": [
                {
                    "id": "q1",
                    "question": "What will you primarily use this laptop for?",
                    "options": ["Software Dev", "Content Creation", "General"],
                    "selection_type": "multi"
                }
            ]
        }
    }
}

// POST /api/v1/chat/{session_id}/clarify
// Request:
{
    "clarification_id": "clar_xyz789",
    "answers": [
        {"question_id": "q1", "selected": ["Software Dev"]}
    ]
}
```

### WebSocket Streaming

```json
// WS /api/v1/chat/stream
// Client sends:
{"session_id": "sess_abc123", "message": "...", "user_id": "user_001"}

// Server streams:
{"event": "token", "data": "Here's"}
{"event": "token", "data": " a"}
{"event": "token", "data": " comparison"}
{"event": "tool_call", "data": {"tool": "rag_search", "query": "..."}}
{"event": "tool_result", "data": {"tool": "rag_search", "chunks": [...]}}
{"event": "clarification", "data": {"questions": [...]}}
// Client responds to clarification:
{"event": "clarify_response", "data": {"answers": [...]}}
// Server continues streaming:
{"event": "token", "data": "Based on"}
{"event": "done", "data": {"sources": [...], "usage": {...}}}
```

---

## 10. Database Schema

### documents.db (Document Store — extended from OpenRAG)

```sql
CREATE TABLE documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_path TEXT,
    file_type TEXT NOT NULL,           -- pdf, docx, xlsx, csv, image, md, html, txt
    file_size INTEGER,
    page_count INTEGER,
    sheet_count INTEGER,               -- For Excel files
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSON                      -- Flexible metadata storage
);

CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_type TEXT NOT NULL,           -- "text" | "table" | "image"
    content TEXT NOT NULL,              -- Text content or markdown table
    structured_data JSON,              -- For tables: {headers, rows}; For images: {description, ocr_text}
    source TEXT,
    page_number INTEGER,
    chapter TEXT,
    char_offset INTEGER,
    metadata JSON
);

-- Full-text search on chunk content
CREATE VIRTUAL TABLE chunks_fts USING fts5(content, content=chunks, content_rowid=chunk_id);

-- Dense vector index (384-dim embeddings)
CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[384]);

-- Semantic cache (model-scoped)
CREATE TABLE cache (
    cache_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_text TEXT NOT NULL,
    query_embedding BLOB NOT NULL,
    response TEXT NOT NULL,
    model_id TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### sessions.db (Session Store)

```sql
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT,                         -- Auto-generated from first message
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSON
);

CREATE INDEX idx_sessions_user ON sessions(user_id);
CREATE INDEX idx_sessions_updated ON sessions(updated_at DESC);

CREATE TABLE turns (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL,                 -- "user" | "assistant" | "system" | "tool"
    content TEXT NOT NULL,
    tool_calls JSON,                   -- [{name, arguments, id}]
    tool_results JSON,                 -- [{tool_call_id, result}]
    token_count INTEGER,               -- For context budget tracking
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_turns_session ON turns(session_id, turn_id);

-- Pending clarifications
CREATE TABLE clarifications (
    clarification_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    questions JSON NOT NULL,
    status TEXT DEFAULT 'pending',      -- "pending" | "answered" | "expired"
    answers JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### memories.db (Long-Term Memory Store)

```sql
CREATE TABLE memories (
    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    fact TEXT NOT NULL,
    category TEXT NOT NULL,             -- "preference" | "entity" | "decision" | "context"
    confidence REAL DEFAULT 1.0,
    source_session_id TEXT,
    source_turn_id INTEGER,
    embedding BLOB,                     -- 384-dim float32 for semantic retrieval
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed TIMESTAMP,
    access_count INTEGER DEFAULT 0,
    is_active BOOLEAN DEFAULT TRUE      -- Soft delete for contradicted memories
);

CREATE INDEX idx_memories_user ON memories(user_id, is_active);
CREATE INDEX idx_memories_category ON memories(user_id, category);

-- Full-text search on memory facts
CREATE VIRTUAL TABLE memories_fts USING fts5(fact, content=memories, content_rowid=memory_id);

-- Dense vector search on memory embeddings
CREATE VIRTUAL TABLE vec_memories USING vec0(embedding float[384]);
```

---

## 11. Build Phases

### Phase 1: Foundation — LLM Provider Layer + Config

**Goal:** Establish the core abstraction that everything else builds on.

**Deliverables:**
- [ ] `src/airrag/config.py` — TOML config loader with all sections
- [ ] `src/airrag/types.py` — Core data types (LLMMessage, LLMResponse, Chunk, TableChunk, etc.)
- [ ] `src/airrag/llm/base.py` — LLMProvider protocol
- [ ] `src/airrag/llm/openai_provider.py` — OpenAI implementation
- [ ] `src/airrag/llm/claude_provider.py` — Anthropic Claude implementation
- [ ] `src/airrag/llm/openai_compat_provider.py` — OpenAI-compatible (Modal/vLLM/Ollama)
- [ ] `src/airrag/llm/llamacpp_provider.py` — Local GGUF (port from OpenRAG)
- [ ] `src/airrag/llm/factory.py` — Provider factory
- [ ] `airrag.toml` — Default configuration file
- [ ] `pyproject.toml` — Package definition + dependencies
- [ ] Unit tests for all providers (mocked API calls)

**Dependencies:** None
**Estimated complexity:** Medium

---

### Phase 2: Storage Layer

**Goal:** Set up all database stores with migration support.

**Deliverables:**
- [ ] `src/airrag/store/document_store.py` — Documents, chunks, vectors, cache (port + extend from OpenRAG)
- [ ] `src/airrag/store/session_store.py` — Session CRUD, turn persistence
- [ ] `src/airrag/store/memory_store.py` — Memory CRUD, semantic search, conflict resolution
- [ ] Database schema creation/migration scripts
- [ ] Unit tests for all stores

**Dependencies:** Phase 1 (config, types)
**Estimated complexity:** Medium

---

### Phase 3: Document Ingestion Pipeline (Extended)

**Goal:** Support all document formats with type-aware chunking.

**Deliverables:**
- [ ] `src/airrag/ingest/detector.py` — Format detection
- [ ] `src/airrag/ingest/parsers/pdf.py` — Port from OpenRAG
- [ ] `src/airrag/ingest/parsers/docx.py` — Port from OpenRAG
- [ ] `src/airrag/ingest/parsers/excel.py` — NEW: Excel/CSV with TableChunk output
- [ ] `src/airrag/ingest/parsers/image.py` — NEW: Vision LLM or OCR fallback
- [ ] `src/airrag/ingest/parsers/markdown.py` — NEW
- [ ] `src/airrag/ingest/parsers/html.py` — NEW
- [ ] `src/airrag/ingest/parsers/text.py` — NEW
- [ ] `src/airrag/ingest/chunker.py` — Type-aware chunking (text/table/image)
- [ ] `src/airrag/ingest/normalizer.py` — Unified output format
- [ ] Unit tests with sample files for each format

**Dependencies:** Phase 2 (document store)
**Estimated complexity:** Medium-High

---

### Phase 4: Retrieval Pipeline (Port from OpenRAG)

**Goal:** Bring over the proven hybrid retrieval system with enhancements.

**Deliverables:**
- [ ] `src/airrag/index/embedder.py` — Port FastEmbed wrapper
- [ ] `src/airrag/index/indexer.py` — Port indexer, extend for TableChunks
- [ ] `src/airrag/retrieve/retriever.py` — Port HybridRetriever, add document filtering
- [ ] `src/airrag/retrieve/reranker.py` — Port FlashRank wrapper
- [ ] `src/airrag/retrieve/query_expander.py` — Port keyword + LLM expansion
- [ ] Integration tests: ingest → index → retrieve → rerank

**Dependencies:** Phase 2 (document store), Phase 3 (parsers)
**Estimated complexity:** Medium (mostly porting)

---

### Phase 5: Tool System

**Goal:** Build the tool framework and implement all agent tools.

**Deliverables:**
- [ ] `src/airrag/tools/base.py` — Tool protocol, ToolDefinition
- [ ] `src/airrag/tools/registry.py` — Tool registration and lookup
- [ ] `src/airrag/tools/rag_search.py` — RAG search tool wrapping retrieval pipeline
- [ ] `src/airrag/tools/analyze.py` — Data analysis tool with pandas for computation
- [ ] `src/airrag/tools/clarify.py` — Interactive clarification tool
- [ ] `src/airrag/tools/product_info.py` — Product details, images, links
- [ ] `src/airrag/tools/memory_search.py` — Past conversation search
- [ ] Unit tests for each tool

**Dependencies:** Phase 1 (LLM), Phase 4 (retrieval)
**Estimated complexity:** Medium

---

### Phase 6: Conversation Engine (Core)

**Goal:** Build the ReAct agent loop and conversation orchestrator.

**Deliverables:**
- [ ] `src/airrag/conversation/engine.py` — ReAct agent loop with tool execution
- [ ] `src/airrag/conversation/session.py` — Session lifecycle management
- [ ] `src/airrag/conversation/context.py` — Context window assembly (system + memory + history + query)
- [ ] Handle clarification flow (pause, wait for user, resume)
- [ ] Handle tool use for providers without native function calling (JSON-mode fallback)
- [ ] Streaming support through the agent loop
- [ ] Integration tests: multi-turn conversations with tool use

**Dependencies:** Phase 1 (LLM), Phase 2 (session store), Phase 5 (tools)
**Estimated complexity:** **High** — most complex component

---

### Phase 7: Memory System

**Goal:** Implement cross-session memory extraction, storage, and retrieval.

**Deliverables:**
- [ ] `src/airrag/conversation/memory.py` — Memory extraction (LLM-driven)
- [ ] Memory retrieval (semantic search on current query)
- [ ] Memory injection into conversation context
- [ ] Memory conflict resolution (new contradicts old)
- [ ] Memory decay/cleanup (unused memories deprioritized)
- [ ] Integration tests: cross-session memory recall

**Dependencies:** Phase 2 (memory store), Phase 6 (conversation engine)
**Estimated complexity:** Medium-High

---

### Phase 8: API Layer

**Goal:** Expose the system via REST API and WebSocket.

**Deliverables:**
- [ ] `src/airrag/api/server.py` — FastAPI app with middleware (CORS, auth placeholder)
- [ ] `src/airrag/api/routes/chat.py` — Chat endpoint + WebSocket streaming
- [ ] `src/airrag/api/routes/sessions.py` — Session CRUD endpoints
- [ ] `src/airrag/api/routes/documents.py` — Document upload and management
- [ ] `src/airrag/api/routes/health.py` — Health check + system info
- [ ] `src/airrag/api/schemas.py` — Pydantic models for all requests/responses
- [ ] API tests with httpx/TestClient

**Dependencies:** Phase 6 (conversation engine)
**Estimated complexity:** Medium

---

### Phase 9: UI (Gradio, Redesigned)

**Goal:** Build a chat-first UI with interactive clarification support.

**Deliverables:**
- [ ] `ui/gradio_app.py` — Chat interface with:
  - Conversation view (multi-turn)
  - Session list sidebar (create/resume/delete)
  - Document upload panel
  - Interactive clarification rendering (options, multi-select)
  - Markdown table rendering
  - Product card rendering (image + links)
  - Provider selection dropdown
  - Settings panel (model, temperature, etc.)
  - Streaming response display

**Dependencies:** Phase 8 (API)
**Estimated complexity:** Medium

---

### Phase 10: Testing & Hardening

**Goal:** End-to-end testing, performance benchmarking, edge case handling.

**Deliverables:**
- [ ] E2E test suite: full conversation flows across all provider types
- [ ] Performance benchmarks: latency per provider, memory usage
- [ ] Stress tests: large documents, many sessions, memory accumulation
- [ ] Error handling audit: API errors, LLM failures, timeout handling
- [ ] Documentation: API docs, deployment guide, configuration reference
- [ ] Edge cases: context window overflow, tool call failures, malformed responses

**Dependencies:** All previous phases
**Estimated complexity:** Medium

---

## 12. Reuse vs Build New

| Component | Source | Action |
|-----------|--------|--------|
| PDF parser | OpenRAG `ingest/parser.py` | **Port directly** |
| DOCX parser | OpenRAG `ingest/parser.py` | **Port directly** |
| Excel/CSV parser | — | **Build new** |
| Image parser | — | **Build new** |
| Markdown/HTML/TXT parsers | — | **Build new** |
| Chunker (text) | OpenRAG `ingest/chunker.py` | **Replaced** — Docling HybridChunker (Session 11) + RCTS fallback |
| Embedder (FastEmbed) | OpenRAG `index/embedder.py` | **Upgraded** — BAAI/bge-m3 1024d GPU (Session 7) |
| HybridRetriever (BM25+Dense+RRF) | OpenRAG `retrieve/retriever.py` | **Port + add** document filtering |
| FlashRank reranker | OpenRAG `retrieve/reranker.py` | **Upgraded** — BAAI/bge-reranker-v2-m3 CrossEncoder (Session 7) |
| Query expander | OpenRAG `retrieve/query_expander.py` | **Port directly** |
| Semantic cache | OpenRAG `generate/cache.py` | **Port + adapt** for new store layout |
| LlamaCpp LLM | OpenRAG `generate/llm.py` | **Port → becomes** `LlamaCppProvider` |
| SQLite store | OpenRAG `store.py` | **Port + split** into 3 stores |
| OpenAI provider | — | **Build new** |
| Claude provider | — | **Build new** |
| OpenAI-compat provider | — | **Build new** |
| Conversation engine | — | **Build new** (core) |
| Memory system | — | **Build new** (core) |
| Tool framework | — | **Build new** (core) |
| Session management | — | **Build new** |
| FastAPI server | — | **Build new** |
| Gradio UI | OpenRAG `ui.py` | **Redesign + rebuild** for chat |

**Summary: ~40% ported from OpenRAG, ~60% new code.**

---

## 13. Critical Design Decisions & Trade-offs

| # | Decision | Choice | Rationale | Risk |
|---|----------|--------|-----------|------|
| 1 | Agent pattern | ReAct loop (LLM decides tools) | Flexible, composable, no hard-coded routing | Local 1-3B models may struggle with tool selection |
| 2 | Memory extraction | LLM-driven after each turn | Higher quality than rule-based heuristics | Extra LLM call per turn (latency + API cost) |
| 3 | Storage engine | SQLite (3 separate databases) | Zero-ops, portable, proven from OpenRAG | Write concurrency limited to 1 writer per DB |
| 4 | Tool use for local models | JSON-mode structured prompting | No native function calling in GGUF | Less reliable than native tool use, needs output validation |
| 5 | Table data preservation | Separate `TableChunk` type with structured data | Enables accurate analytics and comparisons | More complex chunking and storage logic |
| 6 | Clarification flow | Async via WebSocket events | Real-time interactivity | Adds state management complexity (pending clarifications) |
| 7 | Provider abstraction | Single `LLMProvider` protocol | Swap providers via config, no code changes | Lowest-common-denominator API may limit provider-specific features |
| 8 | Context management | Token-budget assembly with history summarization | Prevents overflow across all context window sizes | Summarization loses detail; quality depends on LLM |
| 9 | Async-first architecture | `async/await` throughout | Required for streaming, WebSocket, concurrent tool calls | Adds complexity for local GGUF (llama-cpp is sync, needs `run_in_executor`) |
| 10 | API keys from env vars | `api_key_env` config field | Never store secrets in config files | Requires environment setup documentation |

---

## 14. Risks & Mitigations

### High Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| Local 1-3B models can't reliably select tools | Agent loop fails on Flow B-ii | Provide "simple mode" fallback: direct RAG pipeline (no agent loop) for models below capability threshold |
| Memory extraction quality varies across providers | Inconsistent cross-session recall | Validate extraction output schema; fallback to keyword extraction for weak models |
| Context window overflow on local models (2K-8K) | Conversation history truncated aggressively | Implement sliding window + summarization; limit tool result sizes for small context models |

### Medium Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| SQLite write contention under concurrent users | Slow writes, potential lock errors | WAL mode (already used); consider per-user DB sharding if needed |
| OpenAI-compatible API variance | Some endpoints don't fully implement OpenAI spec | Capability detection at startup; feature flags per endpoint |
| Excel files with complex formatting (merged cells, formulas) | Data loss or mis-parsed tables | Graceful degradation: warn user, extract what's possible |
| Clarification state management | Orphaned clarifications, race conditions | TTL on pending clarifications; single active clarification per session |

### Low Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| Dependency conflicts between providers | Import errors | Lazy imports; optional dependency groups in pyproject.toml |
| Memory store grows unbounded | Disk space, slow searches | LRU eviction + access_count-based cleanup |
| Image parsing fails (OCR quality) | Missing data from images | Log warning; skip gracefully; user can re-upload with better quality |

---

## Appendix A: Dependency List

```toml
# pyproject.toml [project.dependencies]

# --- Core ---
numpy>=1.26.0
pydantic>=2.0.0

# --- LLM Providers ---
openai>=1.0.0                    # OpenAI + OpenAI-compatible
anthropic>=0.40.0                # Claude
llama-cpp-python>=0.3.0          # Local GGUF

# --- Embeddings & Retrieval ---
fastembed>=0.4.0                 # BAAI/bge-small-en-v1.5
sqlite-vec>=0.1.0                # Vector search in SQLite
FlashRank>=0.3.0                 # Cross-encoder reranking
semchunk>=2.0.0                  # Sentence-boundary chunking

# --- Document Parsing ---
pdfplumber>=0.11.0               # PDF
python-docx>=1.1.0               # DOCX
openpyxl>=3.1.0                  # Excel (.xlsx)
beautifulsoup4>=4.12.0           # HTML
markdown-it-py>=3.0.0            # Markdown

# --- API ---
fastapi>=0.110.0
uvicorn>=0.30.0
websockets>=12.0

# --- Utilities ---
psutil>=6.0
huggingface_hub>=0.20.0

# --- Optional ---
# [project.optional-dependencies]
# ui = ["gradio>=5.0.0"]
# ocr = ["pytesseract>=0.3.0", "Pillow>=10.0.0"]
# analytics = ["pandas>=2.0.0"]
# dev = ["pytest>=8.0", "pytest-asyncio>=0.23", "ruff", "httpx"]
```

---

## Appendix B: System Prompt Template

```
You are AirRAG, an intelligent assistant with access to the organization's
knowledge base. You help users find information, analyze data, compare
products, and make informed decisions.

## Your capabilities:
- Search the knowledge base for relevant information (rag_search)
- Analyze structured data — tables, comparisons, statistics (analyze_data)
- Ask clarifying questions when the query is ambiguous (clarify)
- Retrieve product details with images and purchase links (get_product_info)
- Remember important details from past conversations (memory_search)

## Guidelines:
- Always cite your sources with document name and page number
- When comparing items, present data in markdown tables
- If a query is ambiguous or would benefit from understanding the user's
  specific needs, ASK before answering. Present options for the user to choose.
- Be analytically rigorous — use exact numbers from the data, don't approximate
- If the knowledge base doesn't contain relevant information, say so clearly
- Generate markdown tables for structured comparisons
- Include product images and purchase links when available and relevant

## User context from previous sessions:
{memories}

## Current conversation:
{history}
```

---

---

## 15. Production Readiness — Chunking & Retrieval Quality (Sessions 10-11)

### Completed (Session 11)

| # | Task | File(s) | Status |
|---|------|---------|--------|
| 15.1 | Docling HybridChunker integration | `indexer.py`, `docling_parser.py` | [x] |
| 15.2 | Minimum chunk size filter | `indexer.py` — `_filter_short_chunks()` | [x] |
| 15.3 | Maximum chunk size enforcement | `indexer.py` — `_split_oversized_chunks()` | [x] |
| 15.4 | Noise label filtering (page headers/footers/ToC) | `indexer.py` — `_docling_chunk()` | [x] |
| 15.5 | Embedding failure cleanup (zombie state prevention) | `indexer.py` — try/except around embed loop | [x] |
| 15.6 | Re-ingestion + diagnostic comparison | ML Book + Jane Eyre verified | [x] |

### Phase 1 — Immediate (Next Session)

| # | Task | File(s) | Status |
|---|------|---------|--------|
| 15.7 | Make HybridChunker default for auto backend | `indexer.py` — `_should_use_docling_chunker()` | [ ] |
| 15.8 | Fix page attribution (multi-page chunks) | `indexer.py` — `_docling_chunk()` metadata | [ ] |
| 15.9 | Clean chapter/heading extraction | `indexer.py` — post-process headings | [ ] |

### Phase 2 — This Week

| # | Task | File(s) | Status |
|---|------|---------|--------|
| 15.10 | Evaluation framework (30-40 Q&A pairs, MRR/recall) | `tests/eval/` — NEW | [ ] |
| 15.11 | Token-accurate size checks (tiktoken) | `indexer.py` — replace 4x approximation | [ ] |
| 15.12 | Confidence threshold (min reranker score) | `reranker.py`, `retriever.py` | [ ] |

### Phase 3 — Next Week

| # | Task | File(s) | Status |
|---|------|---------|--------|
| 15.13 | Context overlap between chunks | `indexer.py` — post-processing overlap | [ ] |
| 15.14 | Code chunk OCR cleanup | `indexer.py` — regex fix for code chunks | [ ] |
| 15.15 | Content-hash deduplication | `knowledge_store.py` — skip duplicate chunks | [ ] |

### Key Metrics After Session 11

| Metric | Before (Session 10) | After (Session 11) | Target |
|--------|---------------------:|--------------------:|-------:|
| Noise chunks (<100 chars) | 155 | **0** | 0 |
| Oversized chunks (>5000 chars) | 20 | **0** | 0 |
| Page coverage (ML Book) | 79.3% | **89.0%** | >95% |
| Page coverage (Jane Eyre) | 71.7% | **82.5%** | >95% |
| Min chunk size (chars) | 16 | **204** | >150 |
| Max chunk size (chars) | 21,459 | **2,216** | <3000 |
| Chunks in sweet spot (1K-2K) | ~40-55% | **61-88%** | >80% |

---

*Document version: v1.1*
*Created: 2026-03-09*
*Updated: 2026-03-11 (Session 11 — HybridChunker integration + production readiness)*
*Project: AirRAG-V2*
*Source: OpenRAG (E:\ML_WORK\ML_WORK\OpenRAG)*
