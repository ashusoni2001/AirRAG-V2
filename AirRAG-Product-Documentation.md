# AirRAG — Your Data Never Leaves Your Walls

## Product Overview

AirRAG is an enterprise AI assistant that runs **entirely on your own hardware**. Your documents, your conversations, your data — nothing ever leaves your infrastructure. No cloud APIs. No third-party data processing. No compliance risks.

Upload any document — PDFs, spreadsheets, presentations, images, audio, video — and AirRAG reads, understands, and answers questions about them with precise citations back to the original source. All processing happens locally, powered by state-of-the-art open-source AI models that run on a single workstation.

**For organizations that need maximum AI capability without compromise**, AirRAG also supports cloud AI providers like OpenAI (GPT-4) and Anthropic (Claude). Switch between local and cloud with one click — same documents, same interface, same results. Choose the mode that fits your security policy.

---

## Why AirRAG

### The Security Problem with AI Assistants

Most AI-powered document tools require sending your data to external servers — OpenAI, Google, Microsoft, or other cloud providers. For many organizations, this is unacceptable:

- **Regulated industries** (healthcare, finance, legal, defense) cannot send sensitive documents to third-party servers
- **Intellectual property** — trade secrets, proprietary research, and internal strategy documents must stay in-house
- **Compliance frameworks** (GDPR, HIPAA, SOC 2, ITAR) restrict where data can be processed
- **Client confidentiality** — law firms, consultancies, and agencies handle sensitive client data that cannot be exposed

### AirRAG's Answer: Full Local AI

AirRAG solves this by running the **complete AI stack locally** — from document processing to embeddings to the conversational AI model itself:

| Component | Where It Runs | Data Exposure |
|-----------|--------------|---------------|
| Document parsing & OCR | Your machine | None |
| Text understanding & search | Your machine | None |
| Conversational AI (Local LLM) | Your machine | None |
| Speech recognition (audio/video) | Your machine | None |
| Memory & session storage | Your local disk | None |

**Zero data transmission. Zero cloud dependency. Zero trust required.**

### When You Want More Power

AirRAG is built to handle any scale with local models. Modern open-source LLMs (Qwen, Llama, DeepSeek) are more than capable of handling complex queries across large document collections — from technical manuals to legal contracts to research papers.

But when an organization's security policy allows it, AirRAG can also connect to the most powerful cloud AI models available:

- **OpenAI GPT-4 / GPT-4o** — Industry-leading reasoning and analysis
- **Anthropic Claude 3.5 Sonnet** — Exceptional at nuanced, detailed responses

Switching between local and cloud takes one click. No re-indexing. No reconfiguration. The same documents, the same retrieval pipeline, the same interface — just a different brain behind the conversation.

### The Best of Both Worlds

```
+------------------------------------------------------------------+
|                         AirRAG                                    |
|                                                                   |
|  +----------------------------+  +----------------------------+  |
|  |     SECURE MODE            |  |     POWER MODE             |  |
|  |                            |  |                            |  |
|  |  Local LLM (Ollama/GGUF)  |  |  Cloud LLM (GPT-4/Claude) |  |
|  |  100% on-premise           |  |  Maximum capability        |  |
|  |  Zero data leaves          |  |  For non-sensitive work    |  |
|  |  Fully capable at scale    |  |  State-of-the-art models   |  |
|  |                            |  |                            |  |
|  +----------------------------+  +----------------------------+  |
|                                                                   |
|  Same documents. Same pipeline. Same interface. Your choice.      |
+------------------------------------------------------------------+
```

---

## The Knowledge Problem AirRAG Solves

Organizations sit on enormous amounts of knowledge locked inside documents. Finding specific information means:

- Manually opening files, scanning pages, and reading through content
- Remembering which document contains which information
- Repeating the same search across different formats (PDFs, spreadsheets, presentations)
- Losing context between conversations — every search starts from scratch
- **Choosing between AI capability and data security** — until now, you couldn't have both

AirRAG eliminates this friction. Upload your documents once, then ask questions in plain language. The system remembers your preferences across conversations and gets smarter over time. And your data never leaves your control.

---

## How It Works — The End-to-End Flow

### Step 1: Upload Your Documents

Drag and drop any document into AirRAG. The system automatically detects the format and applies the right processing:

- **Text documents** (PDF, Word, PowerPoint) are read page by page, extracting text, tables, and structure
- **Images** are processed with optical character recognition (OCR) to extract text from photos, scanned documents, and diagrams
- **Audio and video** files are transcribed using speech recognition (powered by OpenAI Whisper)
- **Spreadsheets** are parsed with table structure preserved
- **Legacy formats** (old Word .doc, PowerPoint .ppt) are automatically converted before processing

You can choose between three processing quality levels:

| Quality | What It Does | Speed |
|---------|-------------|-------|
| **Fast** | Text and basic tables only | Fastest |
| **Standard** | Text + tables + OCR for scanned content | Balanced |
| **Full** | Everything above + image and chart descriptions | Most thorough |

### Step 2: Intelligent Indexing

Once a document is uploaded, AirRAG breaks it into meaningful sections (not arbitrary cuts) and creates three types of understanding for each section:

1. **Semantic Understanding** — What does this section *mean*? AirRAG creates a mathematical representation of the meaning, so it can find content even when your question uses different words than the document.

2. **Term-Level Understanding** — Which specific words and phrases matter most in this section? AirRAG learns which terms are important (not just counting words, but understanding their relevance).

3. **Token-Level Understanding** — How do individual words in your question relate to individual words in the document? This provides fine-grained matching that catches details the other methods might miss.

All three representations are created in a single pass and stored permanently. Your documents only need to be processed once.

### Step 3: Ask Questions in Natural Language

Type your question the way you'd ask a colleague. AirRAG's intelligent agent decides the best approach:

**Simple factual questions:**
> "What was Jane's salary as a governess?"

The agent searches the knowledge base, finds the relevant passage, and answers with a citation pointing to the exact page.

**Analytical questions:**
> "Compare the different types of machine learning described in the book"

The agent retrieves multiple relevant sections, synthesizes them, and presents a structured comparison table.

**Cross-document questions:**
> "What topics does each of my documents cover?"

The agent searches across all uploaded documents and provides a summary of each.

**Vague or ambiguous questions:**
> "Tell me about the model"

The agent recognizes the ambiguity and asks for clarification: "Which model? The machine learning model from the ML book, or the KORG Pa1000 instrument model?"

### Step 4: Three-Stage Answer Retrieval

When you ask a question, AirRAG runs a sophisticated three-stage process to find the most relevant information:

```
Your Question
     |
     v
Stage 1: BROAD SEARCH
Find the top 100 candidate sections using semantic meaning
+ learned term matching. Casts a wide net.
     |
     v
Stage 2: PRECISION FILTER
Re-examine the 100 candidates using fine-grained
word-level matching (ColBERT). Narrow to top 20.
     |
     v
Stage 3: DEEP RELEVANCE CHECK
A specialized AI model reads each of the 20 candidates
alongside your question and scores true relevance.
Return the top 5 most relevant sections.
     |
     v
Final Answer with Citations [1] [2] [3]
```

Each stage is more precise but slower than the previous one, creating a funnel that balances speed and accuracy.

### Step 5: Cited, Traceable Answers

Every answer includes citation markers — [1], [2], [3] — that link back to the exact source document, page number, and section heading. You can verify any claim by checking the cited source.

Example response:
> Rochester is already married to Bertha Mason [1]. This is revealed at the altar by Mr. Briggs, a solicitor, and Richard Mason, Bertha's brother [2]. Bertha has been kept in the attic of Thornfield Hall [1].
>
> **Sources:**
> [1] jane-eyre.pdf — Page 312, Chapter XXVI
> [2] jane-eyre.pdf — Page 314, Chapter XXVI

### Step 6: The System Remembers You

AirRAG learns from your conversations. After each interaction, it automatically identifies and stores durable facts:

- **Your preferences:** "Prefers detailed technical explanations"
- **Your context:** "Working on the Q3 sales report"
- **Key entities:** "Owns a KORG Pa1000 keyboard"
- **Decisions made:** "Chose Ridge Regression for the prediction model"

In your next conversation — even days later — AirRAG recalls this context and tailors its responses accordingly. You never need to re-explain your background or preferences.

---

## Supported Document Formats

AirRAG accepts **47 file formats** across 7 categories:

### Documents
| Format | Extensions | Notes |
|--------|-----------|-------|
| PDF | .pdf | Full support — text, tables, images, OCR |
| Microsoft Word | .docx, .doc | Modern and legacy formats |
| Microsoft PowerPoint | .pptx, .ppt | Slides with text and tables |
| Microsoft Excel | .xlsx, .xls | Spreadsheets with structure preserved |
| OpenDocument | .odt, .ods, .odp | LibreOffice/OpenOffice formats |
| Rich Text | .rtf | Universal rich text |

### Web and Markup
| Format | Extensions | Notes |
|--------|-----------|-------|
| HTML | .html, .htm | Web pages |
| Markdown | .md | Documentation files |
| CSV | .csv | Comma-separated data |
| LaTeX | .tex | Academic papers |
| AsciiDoc | .adoc | Technical documentation |

### Images (OCR)
| Format | Extensions | Notes |
|--------|-----------|-------|
| Standard images | .png, .jpg, .jpeg | Photos, screenshots, scans |
| High-quality images | .tiff, .tif | Archival and professional scans |
| Other formats | .bmp, .gif, .webp | Bitmap, animated, and web images |

### Audio (Speech-to-Text)
| Format | Extensions | Notes |
|--------|-----------|-------|
| Audio files | .wav, .mp3, .m4a, .aac, .ogg, .flac | Meetings, interviews, podcasts |

### Video (Speech-to-Text)
| Format | Extensions | Notes |
|--------|-----------|-------|
| Video files | .mp4, .avi, .mov, .mkv | Presentations, training videos, lectures |

### Structured Data
| Format | Extensions | Notes |
|--------|-----------|-------|
| Data formats | .json, .xml | APIs, configuration, data exports |
| Database | .sql | SQL scripts and schemas |
| Configuration | .ini, .toml, .yaml, .yml | Config files |
| Logs | .log | System and application logs |
| Plain text | .txt | Any text file |

### Subtitles
| Format | Extensions | Notes |
|--------|-----------|-------|
| WebVTT | .vtt | Video captions and subtitles |

---

## The Intelligent Agent

AirRAG is not a simple search box — it is an intelligent agent that reasons about your question before answering.

### How the Agent Thinks

The agent follows a **Reasoning + Acting** pattern:

1. **Reads** your question and any relevant memories from past conversations
2. **Reasons** about what information it needs — does it need to search the knowledge base? Analyze data? Recall a past conversation?
3. **Acts** by calling the appropriate tool
4. **Evaluates** the result — is it good enough, or should it try a different approach?
5. **Reflects** — if the initial answer seems uncertain ("I'm not sure..." or "I couldn't find..."), the agent automatically retries with a refined search
6. **Responds** with a final, cited answer

This loop can repeat multiple times for complex questions, with the agent refining its approach at each step.

### Five Built-in Tools

| Tool | What It Does | When It's Used |
|------|-------------|----------------|
| **Knowledge Search** | Searches uploaded documents for relevant information | Factual questions, lookups, specific details |
| **Data Analysis** | Retrieves and structures data for comparison, tables, and summaries | "Compare X and Y", "Summarize the data", "Show me a table of..." |
| **Memory Recall** | Retrieves stored facts about the user from past conversations | "What do you remember about me?", or automatically when context is relevant |
| **Conversation History** | Searches past conversations across all sessions | "What did we discuss last time about X?" |
| **Clarification** | Asks the user for more details when a question is too vague | Ambiguous queries, missing context |

The agent decides which tools to use automatically — the user simply asks their question in natural language.

---

## Technology Under the Hood

### AI Models

AirRAG uses specialized AI models for different tasks, each chosen for best-in-class performance:

| Component | Model | Purpose |
|-----------|-------|---------|
| **Document Understanding** | BAAI/bge-m3 | Creates semantic, term-level, and token-level representations of text. Multilingual, supports 100+ languages. |
| **Relevance Scoring** | BAAI/bge-reranker-v2-m3 | Reads query + document together to determine true relevance. Acts as the final quality gate. |
| **Speech Recognition** | OpenAI Whisper (via Docling) | Transcribes audio and video files into searchable text. |
| **OCR** | Docling Vision Models | Reads text from images, scanned documents, and photos. |
| **Conversational AI** | User's choice (see below) | Powers the intelligent agent that reasons and responds. |

### Flexible AI Backend — Security First, Power When You Need It

AirRAG's default and recommended mode is **fully local** — no data ever leaves the organization. For teams that want cloud-scale reasoning on non-sensitive workloads, cloud providers are available with one click.

**Local AI (Recommended for Enterprise)**

| Provider | Models | Data Privacy | Cost |
|----------|--------|-------------|------|
| **Ollama** | Qwen 3.5 (4B-72B), Llama 3.2, DeepSeek R1, Mistral, Gemma | **100% local — zero data leaves your machine** | Free (hardware only) |
| **Local GGUF** | Any open-source model in GGUF format | **100% local — zero data leaves your machine** | Free (hardware only) |

These are not toy models. Modern open-source LLMs handle complex multi-document queries, technical analysis, cross-referencing, and structured data extraction at enterprise scale. A single workstation with a modern GPU can serve an entire team.

**Cloud AI (Optional, for Non-Sensitive Workloads)**

| Provider | Models | Data Privacy | Cost |
|----------|--------|-------------|------|
| **OpenAI** | GPT-4, GPT-4o, o1 | Data sent to OpenAI servers | Pay-per-use |
| **Anthropic** | Claude 3.5 Sonnet, Claude 3 Opus | Data sent to Anthropic servers | Pay-per-use |

Switching between local and cloud takes one click — no re-indexing required. The same documents, the same retrieval pipeline, the same conversation history. Organizations can use local mode for classified work and cloud mode for general productivity, or stay fully local at all times.

### Retrieval Pipeline Options

AirRAG offers two retrieval modes, selectable from the interface:

**Base Mode (Dense + BM25)**
- Uses semantic similarity + traditional keyword matching
- Fast and reliable
- Proven technology used in production systems worldwide

**Full Mode (Dense + Sparse + ColBERT)**
- Uses semantic similarity + learned term matching + fine-grained token interaction
- Three-stage retrieval funnel for maximum precision
- Best-in-class retrieval accuracy for complex queries
- Automatically determines which terms matter most (learned, not rule-based)

### Document Processing Pipeline

Six specialized processing engines work together:

| Engine | Handles | Strength |
|--------|---------|----------|
| **Docling** | PDF, Office, HTML, images, subtitles, audio, video | Structure-preserving, table extraction, OCR |
| **pdfplumber** | PDF (text-only) | Fast, lightweight, reliable for text-heavy PDFs |
| **Marker** | PDF (with images) | GPU-accelerated OCR for image-heavy documents |
| **LibreOffice** | Legacy Office formats (.doc, .ppt, .xls, .rtf, .odt) | Converts to modern format, then processes normally |
| **Structured Parsers** | JSON, XML, SQL, YAML, INI, logs | Format-aware extraction preserving data relationships |
| **Whisper ASR** | Audio and video files | State-of-the-art speech recognition |

The system automatically selects the best engine for each document, or users can override manually.

### Storage Architecture

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Vector Database** | LanceDB | Stores document embeddings for fast similarity search |
| **Metadata Store** | SQLite (WAL mode) | Documents, sessions, memories, conversation history |
| **Sparse Index** | In-memory inverted index | Learned term weights for precise keyword matching |
| **ColBERT Store** | LanceDB (binary blobs) | Token-level vectors for fine-grained matching |

All data is stored locally on disk. No external database servers required.

---

## User Interface

### Web Interface

AirRAG provides a clean web interface accessible from any browser at `http://localhost:7860`.

**Left Sidebar — Controls:**

- **LLM Provider** — Select your AI backend (OpenAI, Anthropic, Ollama, Local)
- **Retrieval Pipeline** — Choose Base or Full retrieval mode
- **Initialize** — Start the system with selected settings
- **Document Upload** — Drag and drop files, select parser and quality, click Index
- **Document List** — See all indexed documents with page and chunk counts
- **Memories** — View what the system remembers about you
- **Sessions** — Create, load, or delete conversation sessions

**Main Area — Chat:**

- Conversational interface with message history
- Copy button on each message
- Real-time responses with tool usage visibility

**Evaluation Tab:**

- Built-in quality testing framework
- Run automated evaluations against predefined question sets
- View per-question scores, failure analysis, and category breakdowns

### REST API

For integration with other systems, AirRAG exposes a complete REST API:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/init` | POST | Initialize system with provider selection |
| `/chat` | POST | Send a message and receive a response |
| `/ws/chat` | WebSocket | Real-time streaming chat |
| `/documents` | GET | List all indexed documents |
| `/documents/upload` | POST | Upload and index a document |
| `/documents/{id}` | DELETE | Remove a document |
| `/sessions` | GET | List user's sessions |
| `/sessions` | POST | Create a new session |
| `/sessions/{id}` | DELETE | Delete a session |
| `/sessions/cleanup` | POST | Remove old sessions |
| `/memories` | GET | List stored memories |
| `/memories/{id}` | DELETE | Remove a memory |
| `/health` | GET | System health and component status |

Interactive API documentation is available at `http://localhost:8000/docs` (Swagger UI).

---

## Cross-Session Memory

One of AirRAG's distinguishing features is its ability to learn and remember across conversations.

### How It Works

1. **During conversation:** You interact naturally — asking questions, providing context, stating preferences
2. **After conversation:** AirRAG's memory system reviews the conversation and extracts durable facts
3. **Next conversation:** Relevant memories are automatically loaded and influence the agent's responses

### What Gets Remembered

| Category | Example | How It's Used |
|----------|---------|--------------|
| **Preferences** | "User prefers concise, bullet-point answers" | Response style is adjusted |
| **Context** | "User is a data scientist working on NLP" | Technical depth is calibrated |
| **Entities** | "User owns a KORG Pa1000 keyboard" | Relevant documents are prioritized |
| **Decisions** | "User chose Ridge Regression for their model" | Past decisions are referenced |

### Privacy and Control

- All memories are stored locally — never sent to external services
- Users can view all stored memories in the sidebar
- Individual memories can be deleted at any time
- Memory extraction can be disabled entirely via configuration

---

## Hardware Requirements

### Minimum Configuration
| Component | Requirement |
|-----------|------------|
| **GPU** | NVIDIA GPU with 6+ GB VRAM (RTX 3060 or better) |
| **RAM** | 16 GB system memory |
| **Storage** | 10 GB free disk space (plus space for documents and indexes) |
| **OS** | Windows 10/11, Linux (Ubuntu 20.04+), macOS |
| **Python** | 3.11 or higher |

### Recommended Configuration
| Component | Recommendation |
|-----------|---------------|
| **GPU** | NVIDIA RTX 4070 or better (8+ GB VRAM) |
| **RAM** | 32 GB system memory |
| **Storage** | SSD with 50+ GB free space |

### VRAM Usage Breakdown
| Component | VRAM |
|-----------|------|
| Document Understanding Model (bge-m3) | ~1.1 GB |
| Relevance Scoring Model (reranker) | ~2.1 GB |
| Local LLM (if using Ollama) | 2-6 GB (model dependent) |
| **Total (with Ollama)** | **~5-9 GB** |

When using cloud providers (OpenAI, Anthropic), the LLM runs remotely and uses no local GPU memory, reducing total VRAM to ~3.2 GB.

---

## Performance Characteristics

| Operation | Typical Time | Notes |
|-----------|-------------|-------|
| System startup (first time) | 60-90 seconds | Loading AI models onto GPU |
| System startup (subsequent) | 10-15 seconds | Models cached |
| Document indexing (100-page PDF) | 30-60 seconds | Depends on parser and quality |
| Document indexing (1000-page PDF) | 5-10 minutes | OCR adds significant time |
| Query response (with retrieval) | 2-5 seconds | Including all three retrieval stages |
| Query response (direct chat) | 1-3 seconds | No retrieval needed |
| Audio/video transcription | ~1x real-time | 10-minute audio takes ~10 minutes |

---

## Demo Walkthrough

This section provides a step-by-step walkthrough for demonstration purposes.

### Demo Scenario: Secure Enterprise Knowledge Assistant

**Setup:** Three documents have been uploaded representing real enterprise use cases:
1. A Victorian novel (813 pages) — demonstrates narrative comprehension across long documents
2. A machine learning textbook (564 pages) — demonstrates technical content with tables, formulas, and code
3. A product manual (1,082 pages) — demonstrates specification lookup in dense technical documentation

**Total: 2,459 pages of diverse content, fully searchable in seconds.**

### Demo Script

**1. System Initialization — Fully Local (30 seconds)**

Open the web interface. Select "Ollama" as the provider. Select "Full (Dense + Sparse + ColBERT)" pipeline. Click Initialize.

*Talking point:* "We're running a fully local AI model. Every component — the language model, the document processing, the search engine — runs on this single machine. No internet connection needed. No data ever leaves this room."

**2. Document Overview (10 seconds)**

Show the document list in the sidebar — three documents with page counts and chunk counts.

*Talking point:* "These three documents represent 2,459 pages of diverse content. AirRAG has read and understood every page."

**3. Simple Factual Question (15 seconds)**

Ask: *"What secret about Rochester is revealed on Jane's wedding day?"*

System searches, finds relevant passages, responds with citations pointing to specific pages.

*Talking point:* "The system found the answer across 2,459 pages in under 3 seconds, with exact page citations."

**4. Technical Question (15 seconds)**

Ask: *"What is the difference between Ridge and Lasso regression?"*

System retrieves technical content, presents a clear comparison with mathematical differences.

*Talking point:* "It handles technical content with the same ease — tables, formulas, code examples."

**5. Cross-Document Analysis (20 seconds)**

Ask: *"Summarize all the documents in my knowledge base. What topics does each cover?"*

System searches across all three documents, identifies each one, and provides a topic summary.

*Talking point:* "One question, three documents, instant synthesis. No manual file-by-file search needed."

**6. Ambiguity Handling (15 seconds)**

Ask: *"Tell me about the model"*

System recognizes ambiguity — "model" could mean ML model or the KORG Pa1000 model. It asks for clarification.

*Talking point:* "The system doesn't guess — it asks. This prevents wasted time on wrong answers."

**7. Memory Demonstration (30 seconds)**

Say: *"My name is Alex. I'm a data scientist interested in NLP and I own a KORG Pa1000."*

Then start a new session and ask: *"What do you remember about me?"*

System recalls the stated facts from the previous session.

*Talking point:* "Cross-session memory means the system gets smarter the more you use it. Context carries forward."

**8. Specification Lookup (15 seconds)**

Ask: *"What CC values do I need to select the Pro Dyno EP sound on the Pa1000?"*

System finds the specific MIDI control change values from the product manual.

*Talking point:* "Even deep technical specifications — buried on page 800 of a 1,082-page manual — are instantly accessible."

**9. Format Demonstration (20 seconds)**

Show the upload dialog with the full list of supported formats. Upload an image (screenshot or scanned document) and show OCR extraction.

*Talking point:* "47 file formats supported. Images are OCR'd. Audio and video are transcribed. Legacy Office files are converted automatically."

---

## Architecture Overview

```
                    +------------------+
                    |   User / Client  |
                    +--------+---------+
                             |
              +--------------+--------------+
              |                             |
     +--------v--------+          +--------v--------+
     |   Web Interface |          |    REST API     |
     |   (Chat + Upload|          |  (14 endpoints) |
     |   + Memory View)|          |  + WebSocket    |
     +--------+--------+          +--------+--------+
              |                             |
              +--------------+--------------+
                             |
                    +--------v--------+
                    | Intelligent Agent|
                    |  (ReAct Loop)    |
                    |  + Self-Reflect  |
                    +--------+--------+
                             |
          +------------------+------------------+
          |         |         |        |        |
    +-----v--+ +---v----+ +-v-----+ +v------+ +v--------+
    |Knowledge| |  Data  | |Memory | |History | |Clarify  |
    | Search  | |Analysis| |Recall | |Search  | |         |
    +-----+---+ +---+----+ +--+---+ +---+---+ +---------+
          |         |          |         |
    +-----v---------v----------v---------v----+
    |         Knowledge Base                   |
    |  Documents + Embeddings + Memories       |
    |  (LanceDB + SQLite, local storage)       |
    +------------------------------------------+
```

---

## Future Roadmap

### Near-Term Enhancements

**Multi-Modal Understanding**
Extend beyond text extraction from images to true visual understanding — interpreting charts, graphs, flowcharts, and diagrams as structured information rather than just extracting text.

**Adaptive Retrieval**
The system will learn which retrieval strategies work best for different question types and automatically adjust. Factual lookups use fast retrieval; analytical questions use deeper multi-stage retrieval.

**Query Routing**
Intelligent classification of incoming questions to route them to the most relevant document collection automatically, without the user specifying which documents to search.

### Medium-Term Vision

**Enterprise Integration**
- Plugin architecture for connecting to existing enterprise systems (SharePoint, Confluence, Google Drive)
- Scheduled document sync — knowledge base stays current as documents change
- Role-based access control — different users see different documents

**Collaborative Knowledge**
- Shared knowledge bases across teams
- Annotation and feedback loops — users can flag incorrect answers to improve retrieval
- Usage analytics — understand which documents are most queried, which questions go unanswered

**Advanced Analytics**
- Trend detection across documents and conversations
- Automated report generation from knowledge base content
- Comparative analysis across document versions (what changed between v1 and v2?)

### Long-Term Vision

**Autonomous Knowledge Worker**
AirRAG evolves from a question-answering system to an autonomous knowledge worker that can:
- Monitor document updates and proactively surface relevant changes
- Generate summaries and briefs without being asked
- Identify knowledge gaps and suggest documents to add
- Chain complex multi-step research tasks autonomously

**Domain Specialization**
- Pre-built knowledge models for specific industries (legal, medical, financial, engineering)
- Domain-specific retrieval tuning — understanding that "consideration" means something different in legal vs. everyday context
- Compliance-aware responses with regulatory citation requirements

**Multi-Language Knowledge Fusion**
The underlying AI model (bge-m3) already supports 100+ languages. Future versions will enable seamless cross-language retrieval — ask a question in English, find the answer in a German document, receive the response in English.

**Enterprise Security & Deployment**
- Air-gapped deployment — fully functional with zero internet access
- On-premise deployment with Docker and Kubernetes orchestration
- Audit logging — complete trail of every query, retrieval, and response
- Encryption at rest for all stored embeddings and documents
- Multi-tenant isolation — multiple teams, fully separated knowledge bases

---

## Glossary

| Term | Simple Explanation |
|------|-------------------|
| **RAG** | Retrieval-Augmented Generation — finding relevant information from documents before generating an answer |
| **Embedding** | A mathematical representation of text that captures its meaning as a list of numbers |
| **Vector Search** | Finding similar content by comparing mathematical representations (like finding the closest point in space) |
| **Chunking** | Breaking long documents into smaller, meaningful sections for better search accuracy |
| **Reranking** | A second pass that deeply reads each search result to confirm it's truly relevant |
| **ColBERT** | A technique that matches individual words in your question against individual words in documents for fine-grained relevance |
| **OCR** | Optical Character Recognition — reading text from images and scanned documents |
| **ASR** | Automatic Speech Recognition — converting spoken audio into searchable text |
| **LLM** | Large Language Model — the AI that understands and generates natural language |
| **VRAM** | Video RAM — memory on the graphics card used by AI models |
| **ReAct** | Reasoning + Acting — the agent pattern where the AI thinks about what to do before doing it |
| **Token** | The smallest unit of text that an AI model processes (roughly one word or word-piece) |

---

---

## Security Summary

| Concern | AirRAG's Answer |
|---------|----------------|
| Where does my data go? | Nowhere. All processing is local. |
| Can I run it without internet? | Yes. Local LLM mode requires zero connectivity. |
| What about the AI model? | Open-source models run on your hardware. No API calls. |
| Is my conversation logged externally? | No. All sessions and memories are stored on local disk. |
| Can I use cloud AI when appropriate? | Yes. One-click switch to GPT-4 or Claude for non-sensitive work. |
| What if I want to go back to local? | One-click switch back. No data was sent while in local mode. |
| Can different teams have separate data? | Yes. Collection-based isolation keeps knowledge bases separate. |

---

*AirRAG — Enterprise AI that keeps your data where it belongs: with you.*
