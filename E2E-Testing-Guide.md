# AirRAG-V2 Enterprise Extension: End-to-End Testing Guide

**Version**: 4.0 | **Date**: 2026-03-30
**Scope**: Gradio UI, REST API, WhatsApp channel, Telegram channel, Knowledge Graph, Voice pipeline, Permissions system, Multilingual support.

---

## Part 1: Environment Setup

### 1.1 Prerequisites

**Hardware minimum**: 8GB VRAM GPU (RTX 4070 or better), 16GB RAM, 50GB disk.
**OS**: Windows 11 or Linux (Ubuntu 22.04+).

### 1.2 Python Environment

```bash
# Create and activate conda environment
conda create -n openrag python=3.11 -y
conda activate openrag

# Install PyTorch with CUDA (adjust CUDA version to match your driver)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies (covers httpx, networkx, sentence-transformers, etc.)
cd A:\ML_WORK\ML_WORK\AirRag-v2
pip install -r requirements.txt

# Install Telegram bot library (if not already in requirements.txt)
pip install "python-telegram-bot>=22.0"

# Install voice pipeline dependencies (OPTIONAL — needed for Part 4 voice tests)
pip install faster-whisper edge-tts

# Note: requirements.txt covers most deps including httpx, networkx,
# sentence-transformers[cross-encoder], lancedb, gradio, fastapi, etc.
```

**Verification** -- run each of these and confirm no `ImportError`:

```bash
python -c "import airrag; print('airrag OK')"
python -c "import lancedb; print('lancedb OK')"
python -c "import sqlite_vec; print('sqlite_vec OK')"
python -c "import httpx; print('httpx OK')"
python -c "import gradio; print('gradio', gradio.__version__)"
python -c "import fastapi; print('fastapi OK')"
python -c "import networkx; print('networkx OK')"
```

Optional voice check:

```bash
python -c "from faster_whisper import WhisperModel; print('faster-whisper OK')"
python -c "import edge_tts; print('edge-tts OK')"
```

### 1.3 Environment Variables

Create a file `A:\ML_WORK\ML_WORK\AirRag-v2\.env` with the following content. The Gradio UI auto-loads this file at startup (see `ui/app.py` lines 23-29).

```bash
# ── API Key for admin endpoint protection ──
# Set this to any secret string. All admin endpoints require this key.
AIRRAG_API_KEY=test-admin-key-2026

# ── WhatsApp Cloud API (Phase 1B tests) ──
# Get these from Meta Business Suite > WhatsApp > API Setup
WHATSAPP_APP_SECRET=your_app_secret_hex_here
WHATSAPP_ACCESS_TOKEN=your_temporary_access_token_here
WHATSAPP_VERIFY_TOKEN=airrag-verify-token-2026
WHATSAPP_PHONE_NUMBER_ID=123456789012345

# ── Telegram Bot API (Phase 1B tests) ──
# Get this from @BotFather on Telegram
TELEGRAM_BOT_TOKEN=1234567890:ABCDEFghijklmnopQRSTUvwxyz

# ── Ollama (default LLM provider) ──
# No env var needed — configured in airrag.toml
# Ensure Ollama is running: ollama serve

# ── Optional: Paid API keys (DO NOT USE FOR TESTING per user preference) ──
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
```

### 1.4 TOML Configuration Changes

Edit `A:\ML_WORK\ML_WORK\AirRag-v2\airrag.toml`. Add these sections at the bottom of the file (they do not exist yet):

```toml
# ── WhatsApp Channel ──────────────────────────────────────────────────────
[whatsapp]
enabled = true
verify_token = "airrag-verify-token-2026"      # Must match WHATSAPP_VERIFY_TOKEN env var
access_token = ""                                # Loaded from WHATSAPP_ACCESS_TOKEN env var
phone_number_id = ""                             # Loaded from WHATSAPP_PHONE_NUMBER_ID env var
api_version = "v21.0"

# ── Telegram Channel ─────────────────────────────────────────────────────
[telegram]
enabled = true
bot_token = ""                                   # Loaded from TELEGRAM_BOT_TOKEN env var
```

For testing without channels (Parts 2-3 only), set `enabled = false` for both.

For graph testing (Part 5), ensure the BGEM3 section exists (it is already in the current TOML if you followed previous sessions):

```toml
# ── BGE-M3 Full Capacity Pipeline ────────────────────────────────────────
[bgem3]
enabled = false     # Set to true only when testing the Full pipeline
```

### 1.5 Meta Business API Setup (WhatsApp)

This is required only for Part 4 (WhatsApp E2E tests). Skip if testing Gradio/API only.

#### Step 1: Create a Meta Developer Account

1. Go to https://developers.facebook.com/ and click "Get Started".
2. Sign in with your Facebook account.
3. You will be asked for phone verification. **Known issue with Indian +91 numbers**: SMS verification often fails. If it does, use the **credit/debit card verification** option instead (Meta charges a small temporary hold that is reversed).
4. Complete the developer registration.

#### Step 2: Create an App

1. From the Meta Developer dashboard, click **Create App**.
2. Use case: select **"Other"** (bottom of the list).
3. App type: select **"Business"**.
4. Name your app (e.g., "AirRAG WhatsApp Bot"), select a Business Portfolio (create one if prompted), and click **Create App**.

#### Step 3: Add WhatsApp Product

1. On your app's dashboard, scroll to "Add Products to Your App".
2. Find **WhatsApp** and click **Set Up**.
3. You are now on the **WhatsApp > API Setup** page.

#### Step 4: Get Your 4 Credentials

You need exactly 4 values for your `.env` file:

| Credential | Where to Find | Notes |
|---|---|---|
| **Access Token** (temporary) | WhatsApp > API Setup > "Temporary access token" section | Click **Generate**. Valid for 24 hours only. Good for testing. |
| **Phone Number ID** | WhatsApp > API Setup > "From" phone number dropdown | A numeric ID like `123456789012345` (not the phone number itself). |
| **App Secret** | App Settings > Basic > "App Secret" | Click **Show**, enter password. A hex string. |
| **Verify Token** | You make this up | Any string you choose (e.g., `airrag-verify-token-2026`). Must match what you put in `.env` and in the webhook config. |

#### Step 5: Get a PERMANENT Access Token (Recommended)

The temporary token expires in 24 hours. For demo/production use, create a permanent System User token:

1. Go to https://business.facebook.com/settings/ (your Business Portfolio settings).
2. Navigate to **Users > System Users** in the left sidebar.
3. Click **Add** to create a new System User. Name it (e.g., "AirRAG Bot"), role: **Admin**.
4. Click **Assign Assets**: select **Apps** in the left panel, find your app, toggle **Full Control**, click **Save Changes**.
5. Back on the System User page, click **Generate New Token**.
6. Select your app from the dropdown.
7. Check these two permissions:
   - `whatsapp_business_messaging`
   - `whatsapp_business_management`
8. Click **Generate Token**. Copy and save it immediately -- it is shown only once.
9. Put this permanent token in `WHATSAPP_ACCESS_TOKEN` in your `.env` file.

#### Step 6: Add Test Recipient Phone Numbers

1. Back in WhatsApp > API Setup, scroll to the **"To"** phone number field.
2. Click **Manage phone number list** and add your personal phone number (with country code, e.g., `+919876543210`).
3. Meta will send a verification code to that number via WhatsApp. Enter it.
4. You can add up to 5 test recipients on the free tier.

#### Step 7: Configure Your .env File

```bash
# WhatsApp Cloud API credentials
WHATSAPP_ACCESS_TOKEN=EAAxxxxxxx_your_permanent_or_temporary_token_here
WHATSAPP_PHONE_NUMBER_ID=123456789012345
WHATSAPP_APP_SECRET=abcdef1234567890abcdef1234567890
WHATSAPP_VERIFY_TOKEN=airrag-verify-token-2026
```

#### Step 8: Set Up the Webhook

**IMPORTANT**: Start AirRAG FIRST, then ngrok in a second terminal. The webhook verification will fail if AirRAG is not running.

1. Start AirRAG (see Section 1.7) in Terminal 1:
   ```bash
   python run.py --provider ollama --api-port 8001
   ```

2. Start ngrok in Terminal 2:
   ```bash
   # Option A: Static domain (if you have an ngrok account with a reserved domain)
   ngrok http 8001 --domain your-static-domain.ngrok-free.dev

   # Option B: Random URL (free tier, changes every restart)
   ngrok http 8001
   ```

3. Note the ngrok HTTPS URL (e.g., `https://abc123.ngrok-free.app`).

4. In Meta Developer Dashboard, go to **WhatsApp > Configuration**:
   - **Callback URL**: `https://abc123.ngrok-free.app/webhooks/whatsapp`
   - **Verify token**: `airrag-verify-token-2026` (must match `WHATSAPP_VERIFY_TOKEN` in your `.env`)
   - Click **Verify and Save**. Meta sends a GET request; AirRAG responds with the challenge.

5. After verification succeeds, **subscribe to webhook fields**:
   - Under "Webhook fields", find `messages` and click **Subscribe**.
   - This tells Meta to send incoming messages to your webhook URL.

**NOTE**: The WhatsApp channel initializes automatically on startup via the FastAPI lifespan hook. There is no need to call `POST /init` separately for WhatsApp -- the webhook endpoints are registered as soon as the server starts, provided the env vars are set correctly.

### 1.6 Telegram BotFather Setup

Required only for Telegram testing.

1. Open Telegram, search for `@BotFather`.
2. Send `/newbot`, follow prompts to name your bot.
3. Copy the bot token (e.g., `1234567890:ABCDEFghijklmnopQRSTUvwxyz`) -- put this in `TELEGRAM_BOT_TOKEN`.
4. **Polling mode (default)**: `run.py` uses long-polling via `python-telegram-bot`, so **no webhook and no ngrok are needed** for Telegram. The bot polls Telegram servers directly.
5. If you previously set a webhook on this bot (from an older setup), delete it:

```bash
curl "https://api.telegram.org/bot<BOT_TOKEN>/deleteWebhook"
```

Expected response: `{"ok":true,"result":true,"description":"Webhook was deleted"}`

**Note**: Webhook mode is still available via the FastAPI endpoint (`POST /webhooks/telegram`) for production deployments behind a reverse proxy, but for local development and testing, polling mode is simpler and requires no public URL.

### Model Preflight & Air-Gapped Mode

On startup, `run.py` checks if all required HuggingFace models are cached locally:
- `BAAI/bge-m3` (embedder)
- `BAAI/bge-reranker-v2-m3` (reranker)
- `Systran/faster-whisper-small` (voice ASR)

If all models are cached → **air-gapped mode** activates (`HF_HUB_OFFLINE=1`). No network calls to HuggingFace.
If any model is missing → downloads proceed during initialization → air-gapped mode activates after init.

First startup may take 5-30 minutes for model downloads (~4 GB total). Subsequent starts are instant.

### 1.7 Starting the Server

**Option D (RECOMMENDED): Unified Launcher**

```bash
cd A:\ML_WORK\ML_WORK\AirRag-v2

# RECOMMENDED: Use port 8001 (port 8000 is often occupied on dev machines)
python run.py --provider ollama --api-port 8001    # All channels + Gradio UI on port 8001

# Other variations:
python run.py --provider ollama --api-port 8001 --no-ui            # Telegram + API only (no Gradio)
python run.py --provider ollama --api-port 8001 --no-telegram      # Gradio + API only (no Telegram)
python run.py --provider ollama --no-api                           # Telegram + Gradio only (no REST API)
```

> **Port note**: Port 8000 is often occupied by other services on Windows. Port 80 is also commonly in use. Use `--api-port 8001` (or any free port) to avoid conflicts. If you see `[Errno 10048] address already in use`, pick a different port.

This boots Telegram polling + Gradio UI + the conversation engine in a single process with a shared `ApplicationContext`. The `.env` file is auto-loaded. This is the recommended way to run the full system for testing.

**Option A: Gradio UI only (isolated testing, Parts 2-3)**

```bash
cd A:\ML_WORK\ML_WORK\AirRag-v2
python ui/app.py
```

This starts the Gradio UI on `http://localhost:7860`. No separate API server is needed for Gradio tests.

**Option B: FastAPI server only (isolated testing, Parts 3-5)**

```bash
cd A:\ML_WORK\ML_WORK\AirRag-v2
# Ensure PYTHONPATH includes the src directory
set PYTHONPATH=A:\ML_WORK\ML_WORK\AirRag-v2\src
uvicorn airrag.api.server:app --host 0.0.0.0 --port 8000 --log-level info
```

**Option C: Both Gradio and API server simultaneously (isolated testing)**

Run them in separate terminals. The Gradio UI uses its own `ApplicationContext`, separate from the API server's context. For channel testing you must use the API server (Option B).

**Note**: Options A-C are for isolated component testing. For full E2E testing (especially Telegram), use Option D.

### 1.8 Verify the Server is Running

**Expected startup logs (when using `python run.py --provider ollama --api-port 8001`):**

```
INFO     AirRAG-V2 starting up
INFO     Telegram bot connected (polling starts after engine init)
INFO     Prompt profile: small (provider=ollama, ctx=8192)
INFO     REST API started on http://localhost:8001
INFO     Telegram bot polling started
INFO     Gradio UI started on http://localhost:7860
INFO     ============================================================
INFO       AirRAG Enterprise is running!
INFO       Default LLM: ollama
INFO       Telegram: ACTIVE (polling mode)
INFO       WhatsApp: ACTIVE (webhook at /webhooks/whatsapp)
INFO       Web UI:   http://localhost:7860
INFO       REST API: http://localhost:8001
INFO
INFO       Channel commands (via Telegram/WhatsApp):
INFO         --provider ollama    Switch this channel to Ollama
INFO         --provider openai    Switch this channel to OpenAI
INFO         --provider anthropic Switch this channel to Anthropic
INFO         --status             Show current status
INFO         --help               Show commands
INFO
INFO       Press Ctrl+C to stop.
INFO     ============================================================
```

> **Note**: The "WhatsApp: ACTIVE" line only appears if `WHATSAPP_ACCESS_TOKEN` and `WHATSAPP_PHONE_NUMBER_ID` are set in `.env`. If they are missing, you will see "WhatsApp: DISABLED (missing WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID)" instead.

**Health check (API server):**

```bash
curl http://localhost:8001/health
```

Expected response when not yet initialized (standalone uvicorn path only -- `run.py` auto-initializes):

```json
{"status": "not_initialized", "provider": null, "components": {}}
```

**Initialize the system (only needed if running standalone uvicorn, NOT needed with run.py):**

```bash
curl -X POST http://localhost:8001/init \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{"provider": "ollama"}'
```

Expected response (fields may vary):

```json
{
  "status": "ok",
  "provider": "ollama",
  "model": "llama3.2:1b",
  "capabilities": "...",
  "tools": ["rag_search", "analyze_data", "document_lookup", "memory_recall", "conversation_history", "ask_clarification"],
  "documents": 23,
  "chunks": 4500
}
```

> **Small-model mode (context < 16,384 tokens):** Only 3 essential tools are registered: `rag_search`, `document_lookup`, `ask_clarification`. Non-essential tools (`analyze_data`, `memory_recall`, `conversation_history`) are skipped to improve tool-calling reliability. This is automatic -- no configuration needed.

**Key checks:**
- `"status": "ok"` -- initialization succeeded.
- `"tools"` list contains at least `rag_search`, `document_lookup`, `ask_clarification`.
- `"documents"` is > 0 if you have previously indexed documents.
- If Ollama is not running, you will get a connection error. Start Ollama first: `ollama serve`.

**Verify health after init:**

```bash
curl http://localhost:8001/health
```

Expected: `"status": "ok"` with `components.knowledge_store`, `components.embedder`, `components.llm` all showing `"status": "ok"`.

### 1.9 Ensure Test Documents are Indexed

If the knowledge base is empty (`"documents": 0` in init response), upload a test document:

```bash
curl -X POST http://localhost:8001/documents/upload \
  -H "X-API-Key: test-admin-key-2026" \
  -F "file=@A:\ML_WORK\ML_WORK\Data_for_AirRag\testing.pdf" \
  -F "parser_backend=auto" \
  -F "parser_quality=standard"
```

This will take several minutes for large documents. Expected response includes `num_pages` and `num_chunks` > 0.

---

## Part 2: Test Scenario 1 -- "The Smart Assistant" (Gradio Web UI)

**What this tests**: Phase 1A conversational Q&A, RAG tool selection, `document_lookup` tool, permission system, `[DOWNLOAD:]` markers.

**Setup**: Start the Gradio UI (`python ui/app.py`). Open `http://localhost:7860` in your browser. Select "ollama" as the provider and click the initialize button. Wait for the status message confirming initialization. Ensure at least one document is indexed (check the sidebar document count).

### Test 2.1: General Knowledge Question (Should NOT Search)

**Input message:**
```
What is the capital of France?
```

**Expected behavior:**
- The assistant answers directly: "Paris" (or similar).
- In the server logs, there should be NO `Tool call: rag_search(...)` log line.
- The response should NOT contain `**Sources:**` or citation markers like `[1]`.
- Response time: under 5 seconds (no tool overhead).

**What to check if it fails:**
- If the LLM calls `rag_search` for this question, the system prompt is not being respected. Check that `DEFAULT_SYSTEM_PROMPT` in `src/airrag/conversation/context.py` is being injected correctly.
- Check the engine logs: `Agent iteration 1/10 -- sending N messages to LLM`. If `tool_calls=1` appears on the next log line, the LLM is over-triggering tools.

### Test 2.2: Simple Greeting (Should NOT Search)

**Input message:**
```
Hi, how are you?
```

**Expected behavior:**
- Natural conversational response like "Hello! I'm doing well, how can I help you today?"
- No tool calls in logs.
- No citations in response.

### Test 2.3: Document-Specific Factual Question (Should Search with Citations)

**Input message (assuming Jane Eyre is indexed):**
```
Who is Mr. Rochester in Jane Eyre? Describe his character.
```

**Expected behavior:**
- The LLM calls `rag_search` with a query like `"Mr. Rochester character Jane Eyre"`.
- Server log shows: `Tool call: rag_search({"query": "..."})`.
- Server log shows: `Tool 'rag_search' completed in X.XXs, result_len=YYYY`.
- The response contains inline citation markers: `[1]`, `[2]`, etc.
- The response ends with a `**Sources:**` section listing the source documents, page numbers, and chunk excerpts.
- Response should contain specific factual content from the novel, not generic knowledge.
- Total response time: 5-30 seconds depending on LLM speed and retrieval.

**What to check if it fails:**
- If no citations appear: check that `_ensure_sources()` in `engine.py` is being called. Look for `collected_sources` in the logs.
- If `rag_search` is not called: the LLM decided the question is general knowledge. This is acceptable but suboptimal. The system prompt instructs: "if the user might want information from their documents, search first."

### Test 2.4: Document Request by Name (Should Call document_lookup)

**Input message:**
```
Can you find the testing.pdf document for me?
```

**Expected behavior:**
- The LLM calls `document_lookup` with a query like `"testing.pdf"` or `"testing"`.
- Server log shows: `Tool call: document_lookup({"query": "testing"})`.
- The response lists the document metadata: filename, type (PDF), pages, size.
- The Gradio UI uses `current_user_id = "admin"`. The user_id `admin` will be looked up in the users table. If no user row exists, `get_user()` returns `None` and the tool treats the role as `"employee"`.
- However, if the `admin` user exists with `role=admin`, admins bypass permission checks and the download link will appear immediately. To test the employee permission flow, create a separate employee user or test via the REST API with a non-admin user_id.

**What to check if it fails:**
- If `rag_search` is called instead of `document_lookup`: the LLM confused "find a document" with "search document content." Check the tool description in the system prompt. The prompt says: "Document requests ("send me the GST file", ...) -> Use `document_lookup`".
- If the document is not found: verify it is indexed by checking `GET /documents` or the Gradio sidebar.

### Test 2.5: Employee Permission Denied (No Download Link)

This test continues from Test 2.4. The Gradio UI uses `current_user_id = "admin"`. If the `admin` user has admin role, this test must be run via the REST API with a non-admin user_id to observe the permission denial.

**Input message:**
```
I need to download the testing.pdf file
```

**Expected behavior:**
- `document_lookup` is called.
- The tool result contains: `(Download requires permission -- contact your admin)`.
- The LLM relays this to the user, explaining they need admin permission.
- There is NO `[DOWNLOAD:/path/to/file]` marker in the raw response.

**Verification via direct tool inspection:**
Open the SQLite database to confirm the user has no permissions:

```bash
# From the project root
python -c "
import sqlite3
conn = sqlite3.connect('data/state.db')
conn.row_factory = sqlite3.Row

# Check users table
users = conn.execute('SELECT * FROM users').fetchall()
print('=== Users ===')
for u in users:
    print(dict(u))

# Check permissions table
perms = conn.execute('SELECT * FROM document_permissions').fetchall()
print('\n=== Permissions ===')
for p in perms:
    print(dict(p))
conn.close()
"
```

Expected: The Gradio user is `admin` (not `default_user`). If testing the employee permission flow, use the REST API with a non-admin user_id such as `test_employee`. That user either does not exist in the users table (treated as employee) or has `role = 'employee'`. The `document_permissions` table has no rows for this user.

### Test 2.6: Admin Grants Permission via API

Now we grant download permission for the testing.pdf document. Note: The Gradio UI uses `current_user_id = "admin"` (not `default_user`). The API examples below use `test_employee` as a non-admin user to demonstrate the permission flow. First, find the document ID:

```bash
curl http://localhost:8001/documents \
  -H "X-API-Key: test-admin-key-2026"
```

Note the `id` field for `testing.pdf` (e.g., `id: 1`). Then:

**Step 1: Create a test employee user if it doesn't exist:**

The Gradio UI uses `current_user_id = "admin"` (admins bypass permission checks). To test the employee permission flow via the REST API, create a separate employee user.

```bash
# Check if user exists
curl http://localhost:8001/admin/users/test_employee \
  -H "X-API-Key: test-admin-key-2026"
```

If this returns 404, manually insert the user:

```bash
python -c "
from airrag.store.state_store import StateStore
store = StateStore('data/state.db')
store.connect()
try:
    store.create_user('test_employee', role='employee', display_name='Test User', channel='web')
    print('User created')
except Exception as e:
    print(f'User may already exist: {e}')
store.close()
"
```

**Step 2: Grant download permission:**

```bash
curl -X POST http://localhost:8001/admin/permissions/grant \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{"user_id": "test_employee", "doc_id": 1}'
```

Expected response:

```json
{"status": "granted", "user_id": "test_employee", "doc_id": 1}
```

**Step 3: Verify permission was stored:**

```bash
curl http://localhost:8001/admin/users/test_employee/permissions \
  -H "X-API-Key: test-admin-key-2026"
```

Expected: `{"user_id": "test_employee", "permitted_doc_ids": [1]}`

### Test 2.7: Employee Retries (Now Gets Download Link)

Go back to the Gradio UI. Send the same message again:

**Input message:**
```
I need to download the testing.pdf file
```

**Expected behavior:**
- `document_lookup` is called.
- This time, the tool result includes the `[DOWNLOAD:/absolute/path/to/data/documents/testing.pdf]` marker because the user now has permission.
- In the Gradio UI, the response should show a clickable link or the download path.
- The raw tool output (visible in server logs) contains: `[DOWNLOAD:A:/ML_WORK/ML_WORK/AirRag-v2/data/documents/testing.pdf]` (or similar absolute path with forward slashes).

**What to check if it fails:**
- If the tool still says "Download requires permission": the user_id passed to `_execute_tool` does not have permission. Check `engine.py` line 672: `kwargs["_user_id"] = user_id`. In the Gradio UI, `current_user_id` is `"admin"` (admins bypass permission checks). For the REST API, verify the user_id in the request matches the user granted permission.
- If the link appears but is not clickable in Gradio: this is the known "Direct RAG citations: PARTIAL" issue listed as P1 in the priority list. The `_make_ref_clickable` method in `engine.py` generates `/gradio_api/file=<path>` URLs, but `[DOWNLOAD:]` markers from `document_lookup` use a different format. This is expected behavior -- the download path is present in the text.

### Test 2.8: Ambiguous Query (Edge Case)

**Input message:**
```
Tell me about testing
```

**Expected behavior:**
- This is deliberately ambiguous. "Testing" could refer to:
  - The indexed document `testing.pdf`.
  - The general concept of software testing.
- The LLM should use its judgment. The system prompt says: "If the user might want information from their documents, search first."
- **Acceptable outcome A**: LLM calls `rag_search("testing")` and returns content from the indexed testing.pdf with citations.
- **Acceptable outcome B**: LLM asks a clarifying question ("Are you asking about the testing.pdf document in your knowledge base, or about software testing in general?") -- this means the `ask_clarification` tool was used.
- **Unacceptable outcome**: LLM gives a generic answer about software testing without checking the knowledge base at all.

### Test 2.9: Hinglish Document Request (Mixed Hindi-English)

**Input message:**
```
Mujhe testing wali PDF file chahiye, download link de do
```

Translation: "I need the testing PDF file, give me the download link."

**Expected behavior:**
- The LLM detects Hinglish and responds in Hinglish.
- `document_lookup` is called with a query like `"testing PDF"` or `"testing"`.
- The response is in Hinglish, e.g., "Testing.pdf file mil gayi. Yeh rahi details:..."
- If the user has permission (from Test 2.6), the download link appears.
- If the user does not have permission, the denial message should also be in Hinglish.
- Document names and file types stay in English (they are metadata, not translatable).

### Test 2.10: Session Continuity (Follow-up Question)

After any of the document-related questions above, send:

**Input message:**
```
How many pages does it have?
```

**Expected behavior:**
- The LLM understands "it" refers to the previously discussed document (testing.pdf).
- The response states the page count from the document metadata.
- This tests the conversation history mechanism in `engine.py`. The previous turns are loaded via `get_recent_turns()` and included in the context.
- The LLM may call `document_lookup` again, or it may answer from the previous tool result in context. Both are acceptable.

**What to check if it fails:**
- If the LLM says "What are you referring to?": the history is not being passed correctly. Check that `build_context()` is receiving `history_turns` with the previous exchange.

> **Provider-aware context (Session 23):** The system now adapts context assembly to the model's context window. For small models (<=8K context), history is capped at ~10 turns and tool definitions are counted in the token budget. The formula is: `available = max_context - system_prompt - tool_tokens - generation_reserve(1500)`.

### Test 2.11: Pipeline Mode Selection

**Steps:**
1. In the Gradio sidebar, locate the pipeline mode dropdown.
2. Select "Full (Dense + Sparse + ColBERT)" pipeline mode.
3. Click Initialize.

**Expected behavior:**
- System initializes with the BGEM3 pipeline.
- Server logs show: `BGEM3 pipeline` (or similar initialization message).
- The status indicator in the sidebar updates to show the active pipeline.
- Subsequent RAG queries use all three retrieval modes (dense, sparse, ColBERT).

**Note**: The Full pipeline requires more GPU memory. If initialization fails with an OOM error, switch back to the default pipeline.

### Test 2.12: Direct RAG Toggle

**Steps:**
1. Enable the "Direct RAG (skip LLM probe)" checkbox in the Gradio sidebar.
2. Send a document question like: `What is Chapter 1 of Jane Eyre about?`

**Expected behavior:**
- The response header shows: `**Direct RAG** (search: X.XXs)` -- this mode bypasses the agent loop and goes straight to retrieval.
- No agent iteration logs appear (no `Agent iteration 1/10` in server logs).
- The response contains retrieved chunks with citations but no LLM reasoning preamble.
- Response time is faster than the normal agent path (no LLM tool-selection overhead).

**What to check if it fails:**
- If the response still shows agent iterations: the Direct RAG toggle is not being passed to the engine. Check the Gradio `chat_handler` function in `ui/app.py`.

### Test 2.13: Ollama Model Selector

**Steps:**
1. In the Gradio sidebar, if using Ollama as provider, look for the model dropdown.
2. The dropdown should list available Ollama models (populated via `ollama list`).
3. Select a different model (e.g., switch from `llama3.2:1b` to another installed model).
4. Send a message and verify the new model is used.

**Expected behavior:**
- The model dropdown is populated with models available on your Ollama instance.
- After selecting a new model, subsequent messages use that model.
- Server logs show the new model name in LLM call entries.

**What to check if it fails:**
- If the dropdown is empty: Ollama may not be running, or the model list API call failed. Check `ollama list` from the terminal.

### Test 2.14: Document Upload and Indexing (Gradio UI)

**Steps:**
1. In the Gradio sidebar, locate the document upload area.
2. Upload a small PDF file (e.g., a 1-2 page test PDF).
3. Wait for the indexing to complete.

**Expected behavior:**
- The UI shows a progress indicator during upload and indexing.
- After indexing completes, the document count in the sidebar increments by 1.
- Server logs show: chunking, embedding, and storage steps completing.
- You can now ask questions about the uploaded document's content.

**What to check if it fails:**
- If upload times out: the file may be too large for the parser. Try a smaller file.
- If chunk count is 0: the parser failed to extract text. Check server logs for parser errors.

### Test 2.15: Session Management (Gradio UI)

**Steps:**
1. **Create a new session**: Click "New Session" (or equivalent button) in the Gradio sidebar.
2. Send a message in the new session (e.g., "Hello, this is session 2").
3. **Switch sessions**: Click on the previous session in the session list.
4. Verify the chat history shows the previous session's messages (not the new session's).
5. **Delete a session**: Select a session and click the delete button.
6. Verify the session is removed from the list.

**Expected behavior:**
- New sessions get a unique session ID and appear in the session list.
- Switching sessions loads the correct conversation history for each.
- Deleting a session removes it from the list and clears its turns from SQLite.
- The currently active session is highlighted in the sidebar.

### Test 2.16: Memory Viewing (Gradio UI)

**Steps:**
1. Have a multi-turn conversation where you share some personal context (e.g., "I am working on a machine learning project about image classification").
2. Navigate to the memory/facts section in the Gradio sidebar (if available).

**Expected behavior:**
- The system may extract facts/memories from your conversation (e.g., "User is working on ML image classification project").
- Memories are listed with their category, fact text, and confidence score.
- Memories are stored in the `memories` table in `data/state.db`.

**Note**: Memory extraction depends on the LLM's ability to identify persistent facts. Smaller models may not extract memories reliably. This feature is best tested with larger models (OpenAI, Anthropic).

---

## Part 3: Test Scenario 2 -- "The Multilingual Conversation" (Gradio + API)

**What this tests**: Phase 2 multilingual support, language detection, response language matching, citation language handling.

**Setup**: Same as Part 2. Ensure at least one document is indexed.

### Test 3.1: Pure Hindi Query About Documents

**Input message (in Gradio):**
```
इस ज्ञान आधार में कौन कौन से दस्तावेज़ हैं?
```

Translation: "What documents are in this knowledge base?"

**Expected behavior:**
- The LLM detects Hindi and responds in Hindi.
- The LLM calls `document_lookup` or `rag_search` to list available documents.
- The response is in Hindi script, listing document names.
- Document filenames remain in English (e.g., "testing.pdf") because they are stored metadata.
- Example response: "इस ज्ञान आधार में निम्नलिखित दस्तावेज़ हैं: 1. testing.pdf (1082 पृष्ठ)..."

### Test 3.2: Hinglish Query (Mixed)

**Input message:**
```
Jane Eyre book mein Mr. Rochester ka kya role hai? Summary de do
```

**Expected behavior:**
- The LLM detects Hinglish and responds in Hinglish.
- `rag_search` is called with query terms from the message (likely in English: `"Mr. Rochester role Jane Eyre"`).
- The response body is in Hinglish. Citations and source references remain in English.
- Example: "Mr. Rochester, Jane Eyre ka main male protagonist hai [1]. Wo Thornfield Hall ka owner hai..."

### Test 3.3: Tamil Query

**Input message:**
```
Jane Eyre புத்தகத்தில் முக்கிய கதாபாத்திரங்கள் யார்?
```

Translation: "Who are the main characters in the Jane Eyre book?"

**Expected behavior:**
- The LLM detects Tamil and responds in Tamil.
- `rag_search` is called.
- The response includes Tamil text with English citation markers `[1]`, `[2]`.
- Note: If the LLM does not know Tamil well (smaller models like Qwen 4B may struggle), an acceptable fallback is responding in English with an apology about limited Tamil support.

### Test 3.4: English Query After Hindi (Verify Language Switches)

Send this immediately after Test 3.1 or 3.2 (in the same session):

**Input message:**
```
Now tell me the same thing in English please
```

**Expected behavior:**
- The LLM detects English and switches its response language to English.
- It references the previous conversation context and provides the same information in English.
- This verifies that the language detection is per-message, not per-session.

### Test 3.5: Marathi Query

**Input message:**
```
या पुस्तकांमध्ये कोणती माहिती आहे?
```

Translation: "What information is in these books?"

**Expected behavior:**
- The LLM detects Marathi and responds in Marathi.
- If the LLM supports Marathi (larger models do), the response is in Marathi script.
- If the model lacks Marathi capability, it may respond in Hindi or English -- note this as a language coverage gap, not a system bug.

### Test 3.6: Verify Citations Stay in Original Document Language

**Input message:**
```
Jane Eyre की कहानी क्या है? विस्तार से बताओ
```

Translation: "What is the story of Jane Eyre? Tell me in detail."

**Expected behavior:**
- Response body is in Hindi.
- The `**Sources:**` section at the bottom lists English source references because the indexed documents are in English.
- Example:
  ```
  **Sources:**
  [1] Jane_Eyre.pdf -- p.45 -- "Chapter 12: Mr. Rochester..."
  [2] Jane_Eyre.pdf -- p.102 -- "Jane's journey to..."
  ```
- The citation content (chapter titles, text excerpts) remains in the document's original language (English), not translated.

### Test 3.7: REST API -- Hindi Chat Request

This tests the same multilingual capability via the REST API instead of Gradio.

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{
    "message": "Jane Eyre किताब के बारे में बताओ",
    "user_id": "default_user"
  }'
```

**Expected response structure:**

```json
{
  "response": "Jane Eyre Charlotte Brontë की एक क्लासिक उपन्यास है...[1]...\n\n**Sources:**\n[1] Jane_Eyre.pdf...",
  "session_id": "sess_xxxxxxxxxxxx",
  "tools_used": [
    {"name": "rag_search", "query": "Jane Eyre"}
  ]
}
```

**Key checks:**
- `"response"` is in Hindi (Devanagari script).
- `"tools_used"` shows `rag_search` was called.
- `"session_id"` is auto-generated (since none was provided).
- HTTP status is 200.

### Test 3.8: REST API -- Session Continuity

Use the `session_id` from Test 3.7:

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{
    "message": "इसके मुख्य पात्र कौन हैं?",
    "session_id": "<session_id_from_3.7>",
    "user_id": "default_user"
  }'
```

**Expected:**
- The LLM understands "इसके" ("its") refers to Jane Eyre from the previous turn.
- Response is in Hindi, listing characters from Jane Eyre.
- The same `session_id` is returned.

---

## Part 4: Test Scenario 3 -- "WhatsApp End-to-End"

**What this tests**: Phase 1B WhatsApp integration, webhook verification, signature verification, message routing, permissions via channel, voice notes, deduplication.

**Prerequisites**:
- AirRAG running via `python run.py --provider ollama --api-port 8001` (system auto-initializes on startup).
- ngrok tunnel active in a second terminal (`ngrok http 8001`), public URL noted.
- Meta webhook configured with the ngrok URL (see Section 1.5 Step 8).
- WhatsApp env vars set in `.env` (`WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_APP_SECRET`, `WHATSAPP_VERIFY_TOKEN`).
- TOML has `whatsapp.enabled = true`.
- WhatsApp channel initializes automatically on startup -- no separate `POST /init` needed for the webhook.

### Test 4.1: Webhook Verification

This simulates Meta's verification challenge. Run this curl command:

```bash
curl -v "http://localhost:8001/webhooks/whatsapp?hub.mode=subscribe&hub.challenge=test_challenge_12345&hub.verify_token=airrag-verify-token-2026"
```

**Expected response:**
- HTTP 200.
- Response body is exactly: `test_challenge_12345` (plain text, no JSON).
- Server log shows: `WhatsApp webhook verified successfully`.

**Failure test -- wrong verify token:**

```bash
curl -v "http://localhost:8001/webhooks/whatsapp?hub.mode=subscribe&hub.challenge=test_challenge_12345&hub.verify_token=wrong-token"
```

**Expected:** HTTP 403, body: `Verification failed`.

### Test 4.2: Simulate Incoming Text Message

Since you may not have immediate access to the Meta test tool, simulate a WhatsApp incoming message by posting the webhook payload directly:

```bash
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "id": "123456789",
      "changes": [{
        "value": {
          "messaging_product": "whatsapp",
          "metadata": {
            "display_phone_number": "919876543210",
            "phone_number_id": "123456789012345"
          },
          "contacts": [{
            "profile": {"name": "Test User"},
            "wa_id": "919999888877"
          }],
          "messages": [{
            "from": "919999888877",
            "id": "wamid.test_msg_001",
            "timestamp": "1711111111",
            "type": "text",
            "text": {"body": "Hello, what documents do you have?"}
          }]
        },
        "field": "messages"
      }]
    }]
  }'
```

**Expected response:**
- HTTP 200, JSON: `{"status": "ok"}` (returned immediately, within 1 second).
- Processing happens asynchronously via `asyncio.create_task`.

**Server logs to verify (check within 10-30 seconds):**
1. `[whatsapp] Message from whatsapp_919999888877 (role=employee): Hello, what documents do you have?`
2. `Agent iteration 1/10 -- sending N messages to LLM`
3. Either `Tool call: rag_search(...)` or `Tool call: document_lookup(...)` or a direct answer.
4. `Sent WhatsApp message to 919999888877: text` -- this means the adapter attempted to send a response back via Meta Cloud API.

**Note**: The actual send to WhatsApp will fail if the access token is invalid or the recipient is not a test number. That is expected for simulated tests. The important thing is that the full pipeline executed: parse -> route -> engine -> adapter.send_text.

**User auto-creation check:**

```bash
curl http://localhost:8001/admin/users/whatsapp_919999888877 \
  -H "X-API-Key: test-admin-key-2026"
```

Expected: User exists with `"role": "employee"`, `"channel": "whatsapp"`, `"channel_user_id": "919999888877"`, `"display_name": "Test User"`.

### Test 4.2b: WhatsApp Greeting (Simple Response, No RAG)

Send a simple greeting via real WhatsApp (or simulate as in 4.2 with a different message body and message ID):

**Message body:** `Hello`

**Expected behavior:**
- The LLM responds with a greeting, no tools are called.
- Server logs show NO `Tool call: rag_search(...)` line.
- Response is conversational (e.g., "Hello! How can I help you today?").

### Test 4.2c: WhatsApp RAG Search (Knowledge Question)

**Message body:** `What is Ridge vs Lasso regression?` (assumes ML Book is indexed)

**Expected behavior:**
- The LLM calls `rag_search` with a query related to Ridge and Lasso regression.
- Server log shows: `Tool call: rag_search({"query": "Ridge vs Lasso regression"})`.
- The response contains cited content from the ML Book with `[1]`, `[2]` markers and a `**Sources:**` section.
- If the ML Book is not indexed, the LLM may answer from general knowledge (acceptable but suboptimal -- index the ML Book first for best results).

### Test 4.2d: WhatsApp Document Request (File Sent as Attachment)

**Message body:** `Send me the testing.pdf file`

**Expected behavior (for admin users):**
- The LLM calls `document_lookup` with query "testing.pdf".
- The tool returns a `[DOWNLOAD:/path/to/testing.pdf]` marker (admins bypass permission checks).
- The message router detects the `[DOWNLOAD:]` pattern and calls `adapter.send_document()` to send the file as a WhatsApp attachment.
- Server log shows: `Sent WhatsApp message to <phone>: document`.

**Expected behavior (for employee users without permission):**
- The tool returns: `(Download requires permission -- contact your admin)`.
- The LLM relays the permission denial. No file is sent.

### Test 4.3: Document Upload via WhatsApp

Simulate a document message:

```bash
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "id": "123456789",
      "changes": [{
        "value": {
          "messaging_product": "whatsapp",
          "contacts": [{
            "profile": {"name": "Test User"},
            "wa_id": "919999888877"
          }],
          "messages": [{
            "from": "919999888877",
            "id": "wamid.test_msg_002",
            "type": "document",
            "document": {
              "id": "media_id_12345",
              "mime_type": "application/pdf",
              "filename": "report.pdf",
              "caption": "Please index this"
            }
          }]
        },
        "field": "messages"
      }]
    }]
  }'
```

**Expected behavior:**
- The router detects `message_type == MessageType.DOCUMENT` and calls `_handle_document_upload`.
- Permission check: `can_upload(user)` returns `False` because the user is an employee.
- The adapter sends back: "You don't have permission to upload documents. Please contact your admin."
- Server log shows the permission denial.

**To test successful upload**, first promote the user to admin:

```bash
curl -X PUT http://localhost:8001/admin/users/whatsapp_919999888877/role \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{"role": "admin"}'
```

Then resend the document message (with a different `message_id` to avoid deduplication):

```bash
# Same payload as above but change message ID to wamid.test_msg_003
```

Now the upload is attempted. The media download step will fail (the `media_id_12345` is fake), but the log will show the attempt: `Failed to download media: ...`. This confirms the permission gate is working correctly.

### Test 4.4: Permission Check -- Employee Asks for Document Download

```bash
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "id": "123456789",
      "changes": [{
        "value": {
          "messaging_product": "whatsapp",
          "contacts": [{
            "profile": {"name": "Employee User"},
            "wa_id": "919999777766"
          }],
          "messages": [{
            "from": "919999777766",
            "id": "wamid.test_msg_004",
            "type": "text",
            "text": {"body": "Send me the testing.pdf file"}
          }]
        },
        "field": "messages"
      }]
    }]
  }'
```

**Expected:**
- New user `whatsapp_919999777766` auto-created as employee.
- LLM calls `document_lookup` with user_id `whatsapp_919999777766`.
- Tool returns: `(Download requires permission -- contact your admin)`.
- LLM response relays the permission denial.
- No `[DOWNLOAD:]` marker in the response.

### Test 4.5: Admin Grants Permission, Employee Retries

```bash
# Grant permission
curl -X POST http://localhost:8001/admin/permissions/grant \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{"user_id": "whatsapp_919999777766", "doc_id": 1}'

# Employee retries (new message ID)
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "id": "123456789",
      "changes": [{
        "value": {
          "messaging_product": "whatsapp",
          "contacts": [{
            "profile": {"name": "Employee User"},
            "wa_id": "919999777766"
          }],
          "messages": [{
            "from": "919999777766",
            "id": "wamid.test_msg_005",
            "type": "text",
            "text": {"body": "Send me the testing.pdf file"}
          }]
        },
        "field": "messages"
      }]
    }]
  }'
```

**Expected:**
- `document_lookup` now returns the `[DOWNLOAD:/path/to/testing.pdf]` marker.
- The router's `_deliver_response` method detects the `[DOWNLOAD:]` pattern via regex.
- The router calls `validate_download_path()` to ensure the path is within `data/documents`.
- If valid, `adapter.send_document()` is called to send the file as a WhatsApp attachment.
- Server log: `Sent WhatsApp message to 919999777766: document` (will fail with fake tokens, but the attempt is logged).

### Test 4.6: Voice Note Test

> **Note:** The system uses Whisper `small` model (244M params, ~500MB VRAM) for STT. This provides 2-3x better accuracy than the `base` model.

This requires `faster-whisper` and `edge-tts` to be installed.

```bash
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "id": "123456789",
      "changes": [{
        "value": {
          "messaging_product": "whatsapp",
          "contacts": [{
            "profile": {"name": "Voice User"},
            "wa_id": "919999666655"
          }],
          "messages": [{
            "from": "919999666655",
            "id": "wamid.test_msg_006",
            "type": "audio",
            "audio": {
              "id": "media_voice_001",
              "mime_type": "audio/ogg"
            }
          }]
        },
        "field": "messages"
      }]
    }]
  }'
```

**Expected behavior flow:**
1. Router detects `MessageType.VOICE`, calls `_handle_voice_message`.
2. Attempts to download media via `adapter.download_media("media_voice_001")` -- will fail with fake media ID.
3. Server log: `Failed to download voice note: ...`
4. Adapter sends: "Failed to download voice message."

**If faster-whisper is NOT installed:**
- Log shows: `Voice support is not available. Please send a text message instead.`
- This is the expected graceful degradation.

**To test the full voice pipeline with real audio**: you need a real WhatsApp test phone. Send a voice note from your phone. The pipeline: download OGG -> Whisper transcription -> engine -> text response + TTS voice reply.

### Test 4.7: Session Continuity

Send two messages from the same WhatsApp user:

```bash
# Message 1
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "changes": [{
        "value": {
          "contacts": [{"profile": {"name": "Session User"}, "wa_id": "919999555544"}],
          "messages": [{
            "from": "919999555544",
            "id": "wamid.test_msg_007",
            "type": "text",
            "text": {"body": "What is Jane Eyre about?"}
          }]
        }
      }]
    }]
  }'

# Wait 15-30 seconds for processing, then send Message 2
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "changes": [{
        "value": {
          "contacts": [{"profile": {"name": "Session User"}, "wa_id": "919999555544"}],
          "messages": [{
            "from": "919999555544",
            "id": "wamid.test_msg_008",
            "type": "text",
            "text": {"body": "Who is the main character?"}
          }]
        }
      }]
    }]
  }'
```

**Expected:**
- Both messages use the same session: `channel_whatsapp_919999555544` (the router creates a deterministic session ID per user via `f"channel_{user_id}"`).
- The second message has access to the first exchange in its history.
- The LLM understands "the main character" refers to Jane Eyre.

**Verification:**

```bash
python -c "
from airrag.store.state_store import StateStore
store = StateStore('data/state.db')
store.connect()
turns = store.get_turns('channel_whatsapp_919999555544')
for t in turns:
    print(f'{t.role}: {t.content[:80]}')
store.close()
"
```

Expected: 4 turns (user, assistant, user, assistant) in order.

### Test 4.8: Deduplication (Same message_id Ignored)

Resend the exact same payload from Test 4.7 Message 1 (same `wamid.test_msg_007`):

```bash
curl -X POST http://localhost:8001/webhooks/whatsapp \
  -H "Content-Type: application/json" \
  -d '{
    "object": "whatsapp_business_account",
    "entry": [{
      "changes": [{
        "value": {
          "contacts": [{"profile": {"name": "Session User"}, "wa_id": "919999555544"}],
          "messages": [{
            "from": "919999555544",
            "id": "wamid.test_msg_007",
            "type": "text",
            "text": {"body": "What is Jane Eyre about?"}
          }]
        }
      }]
    }]
  }'
```

**Expected:**
- HTTP 200, JSON: `{"status": "ok"}`.
- Server log: `Duplicate WhatsApp message skipped: wamid.test_msg_007`.
- **Note**: This log is at `DEBUG` level. To see it, start the server with `--log-level debug`.
- No new turns added to the session.
- No new LLM call.

The deduplication cache is in `_seen_messages` (OrderedDict, max 5000 entries) in `src/airrag/channels/whatsapp/webhook.py`.

---

## Part 4B: Test Scenario 3B -- "Telegram End-to-End (Polling Mode)"

**What this tests**: Telegram bot integration via polling mode, text messaging, special commands, voice notes, document upload, session continuity.

**Prerequisites**:
- `TELEGRAM_BOT_TOKEN` set in `.env` (from BotFather).
- System started via `python run.py --provider ollama` (Option D).
- At least one document indexed.
- Any previous webhook on this bot deleted (see Section 1.6 step 5).

### Test 4B.1: Bot /start Command

1. Open Telegram, find your bot (search by the username you gave it in BotFather).
2. Send `/start`.

**Expected behavior:**
- The bot responds with a welcome message containing the bot name.
- Server log shows: `[telegram.polling] Message from telegram_<your_user_id>`.
- A user record `telegram_<your_user_id>` is auto-created in the users table with `role=employee`, `channel=telegram`.

### Test 4B.2: Text Message

**Input message:**
```
What documents do you have?
```

**Expected behavior:**
- The bot responds with a document list or a general response about available documents.
- Server log shows: `[telegram.polling] Message from telegram_<your_id>`.
- The LLM calls `document_lookup` or `rag_search` depending on its judgment.
- Response is delivered as a Telegram text message (Markdown formatting may be applied).

### Test 4B.3: /clear Command (Session Reset)

**Input message:**
```
/clear
```

**Expected behavior:**
- The bot responds with a confirmation message that the session history has been cleared.
- All previous turns for this Telegram user's session are deleted from SQLite.
- The next message starts a fresh conversation (no memory of previous exchanges).
- This is handled directly by the polling bot, not by the conversation engine.

**Verification**: After `/clear`, send a follow-up like "Who is the main character?" (without mentioning any book). The bot should NOT know what book you were discussing previously.

### Test 4B.4: /status Command

**Input message:**
```
/status
```

**Expected behavior:**
- The bot responds with a status message showing:
  - Current LLM provider (e.g., "ollama")
  - Model name (e.g., "qwen3.5:4b")
  - Number of registered tools (e.g., 3 or 6)
  - Number of indexed documents
  - Server uptime
- This is handled directly by the polling bot, not by the conversation engine.

### Test 4B.5: /switchmode Command (Provider Switching)

**Input message:**
```
/switchmode ollama
```

**Expected behavior:**
- The bot responds with a confirmation that the provider has been switched (or confirmed if already on that provider).
- Subsequent messages use the specified provider.
- Valid options: `ollama`, `openai`, `anthropic`, `local`.

**Test invalid input:**
```
/switchmode invalid_provider
```
- The bot responds with an error message listing valid provider options.

### Test 4B.6: Channel Commands (Legacy Format)

Test the double-dash command system (alternative to slash commands):

1. Send `--provider ollama` to switch/confirm provider.
2. Send `--status` to check current status.
3. Send `--help` to see available commands.

**Expected behavior:**
- Each command returns an informational response.
- These are intercepted by the Telegram polling handler before reaching the conversation engine.
- Server logs show the command being handled.

### Test 4B.7: Voice Note (if voice deps installed)

> **Note:** The system uses Whisper `small` model (244M params, ~500MB VRAM) for STT. This provides 2-3x better accuracy than the `base` model.

Send a voice note via Telegram (hold the microphone button and record a short message).

**Expected behavior (with faster-whisper + edge-tts installed):**
- The bot downloads the voice file via Telegram Bot API.
- Whisper transcribes the audio to text.
- The transcribed text is processed by the conversation engine.
- The bot responds with both a text message and a voice reply (OGG audio).
- Server log shows: `Voice transcription: "<transcribed text>"`.

**Expected behavior (without voice deps):**
- The bot responds: "Voice support is not available. Please send a text message instead."

### Test 4B.8: Document Upload via Telegram

Send a PDF file to the bot (attach a file in Telegram).

**Expected behavior:**
- If the user has `admin` role: the document is downloaded, indexed, and a confirmation is sent.
- If the user has `employee` role (default): the bot responds with a permission denied message ("You don't have permission to upload documents. Please contact your admin.").
- To test successful upload, first promote the user to admin:

```bash
curl -X PUT http://localhost:8001/admin/users/telegram_<your_user_id>/role \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{"role": "admin"}'
```

Then resend the file.

### Test 4B.9: Session Continuity

1. Send: `What is Jane Eyre about?`
2. Wait for the response.
3. Send: `Who is the main character?`

**Expected behavior:**
- The bot understands "main character" refers to Jane Eyre from the previous message.
- Both messages use the same session: `channel_telegram_<your_user_id>`.
- The second response names Jane Eyre as the main character without needing to be told which book.

**Verification:**

```bash
python -c "
from airrag.store.state_store import StateStore
store = StateStore('data/state.db')
store.connect()
# Replace <your_user_id> with your actual Telegram user ID
turns = store.get_turns('channel_telegram_<your_user_id>')
for t in turns:
    print(f'{t.role}: {t.content[:80]}')
store.close()
"
```

Expected: Multiple turns (user, assistant pairs) in chronological order.

---

## Part 5: Test Scenario 4 -- "Knowledge Graph Explorer"

**What this tests**: Phase 4 graph RAG, entity extraction via LLM, `graph_search` tool, relational queries vs. factual queries.

**Prerequisites**:
- System initialized with Ollama.
- At least one document indexed.
- **Important**: Entity extraction uses LLM calls. For a 1000-chunk document, this means ~1000 LLM calls at ~2-5 seconds each. Plan for 30-90 minutes for extraction on a local LLM.

### Test 5.1: Run Entity Extraction

Entity extraction is not triggered automatically during indexing. You must run it manually.

```python
# Save this as scripts/extract_graph.py and run it
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from airrag.config import AirRAGConfig
from airrag.graph.extractor import extract_from_chunks
from airrag.graph.store import GraphStore
from airrag.llm.client import LLMClient
from airrag.store.knowledge_store import KnowledgeStore
from airrag.index.embedder import create_embedder

async def main():
    config = AirRAGConfig.from_toml("airrag.toml")
    config.llm.provider = "ollama"

    # Initialize LLM
    llm = LLMClient(config)
    await llm.initialize()

    # Initialize knowledge store
    embedder = create_embedder(
        model_name=config.embedder.model_name,
        device="cpu",  # CPU is fine for this
    )
    ks = KnowledgeStore(config.storage.knowledge_db)
    ks.connect(embedding_dim=embedder.dimension)

    # Get all chunks
    # Note: This fetches all chunks from the base store.
    # For BGEM3, you would need to query the bgem3_store.
    docs = ks.list_documents()
    print(f"Found {len(docs)} documents")

    # For testing, use a small subset (first 50 chunks)
    all_chunks = []
    for doc in docs[:1]:  # Just the first document
        chunks = ks.get_document_chunks(doc.id)
        for c in chunks[:50]:  # First 50 chunks
            all_chunks.append((c.chunk_id, c.text))

    print(f"Extracting from {len(all_chunks)} chunks")
    print(f"Estimated time: {len(all_chunks) * 3}s ({len(all_chunks) * 3 / 60:.1f} min)")

    # Initialize graph store
    graph = GraphStore(persist_path="data/knowledge_graph.json")
    graph.load()  # Load existing if any

    # Extract
    total = await extract_from_chunks(
        llm=llm,
        chunks=all_chunks,
        graph_store=graph,
        batch_size=5,
    )

    print(f"\nExtraction complete: {total} entities+relationships")
    print(f"Graph: {graph.node_count} entities, {graph.edge_count} relationships")

    # Save
    graph.save()
    await llm.shutdown()
    ks.close()

asyncio.run(main())
```

Run it:

```bash
cd A:\ML_WORK\ML_WORK\AirRag-v2
python scripts/extract_graph.py
```

**Expected output:**
```
Found 23 documents
Extracting from 50 chunks
Estimated time: 150s (2.5 min)
Graph extraction starting: 50 chunks, 50 LLM calls. Estimated: ~150s local, ~$0.15 cloud (GPT-4o-mini)
Graph extraction progress: 5/50 chunks (12 entities, 8 relationships so far)
...
Graph extraction progress: 50/50 chunks (87 entities, 65 relationships so far)
Extraction complete: 152 entities+relationships
Graph: 87 entities, 65 relationships
Graph saved: 87 nodes, 65 edges -> data/knowledge_graph.json
```

### Test 5.2: Verify Graph JSON is Created

```bash
python -c "
import json
with open('data/knowledge_graph.json') as f:
    data = json.load(f)
print(f'Entities: {len(data[\"entities\"])}')
print(f'Relationships: {len(data[\"relationships\"])}')
# Print first 5 entity names
for name in list(data['entities'].keys())[:5]:
    ent = data['entities'][name]
    print(f'  {name} ({ent[\"entity_type\"]})')
# Print first 5 relationships
for rel in data['relationships'][:5]:
    print(f'  {rel[\"source\"]} --[{rel[\"relation\"]}]--> {rel[\"target\"]}')
"
```

**Expected**: Non-empty entities and relationships. Entity names should be normalized to lowercase.

### Test 5.3: Verify graph_search Tool Appears in Tool List

Restart the API server (or Gradio UI) and reinitialize:

```bash
curl -X POST http://localhost:8001/init \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-admin-key-2026" \
  -d '{"provider": "ollama"}'
```

**Expected:**
- The `"tools"` array in the response now includes `"graph_search"`.
- Server log: `Knowledge graph loaded: 87 entities, 65 relationships`.
- Server log: `Registered tool: graph_search`.

**If graph_search is NOT in the tools list:**
- The graph has zero nodes. Check that `data/knowledge_graph.json` exists and has data.
- The condition in `app.py` line 178: `if self._graph_store.node_count > 0:` must be true.

### Test 5.4: Ask a Relational Question (Should Call graph_search)

**Input message (Gradio or API):**
```
How is Mr. Rochester related to Thornfield Hall in the book?
```

**Expected behavior:**
- The LLM recognizes this as a relational question and calls `graph_search`.
- Server log: `Tool call: graph_search({"query": "Mr. Rochester Thornfield Hall", ...})`.
- The tool searches for entities matching "rochester" and "thornfield" in the graph.
- The response includes relationship information from the graph, e.g., "Rochester owns/lives at Thornfield Hall."
- The response ends with graph stats: `Graph: 87 entities, 65 relationships`.

**Acceptable alternative**: If the LLM calls `rag_search` instead (because it interprets the question as factual rather than relational), that is not a bug. The LLM makes judgment calls about which tool to use. The graph_search tool description says: "Use this when the user asks about connections, relationships, or wants to explore how things are related."

### Test 5.5: Ask a Factual Question (Should Call rag_search, NOT graph_search)

**Input message:**
```
What happens in Chapter 1 of Jane Eyre?
```

**Expected behavior:**
- The LLM calls `rag_search` (not `graph_search`) because this is a factual content question.
- Server log: `Tool call: rag_search({"query": "Chapter 1 Jane Eyre"})`.
- The response contains chapter content with citations.
- `graph_search` is NOT called.

### Test 5.6: Verify Graph Stats in Response

**Input message:**
```
Search the knowledge graph for any entities related to "love"
```

**Expected behavior:**
- `graph_search` is called with `query="love"`.
- If entities matching "love" exist in the graph, they are listed with their connections.
- The response footer includes: `Graph: N entities, M relationships` (from `graph_store.node_count` and `graph_store.edge_count`).
- If no entities match "love", the response says: "No entities found matching 'love' in the knowledge graph."

---

## Part 6: Failure Checklist

### 6.1: Common Error Messages and Causes

| Error | Cause | Fix |
|-------|-------|-----|
| `System not initialized. POST /init first.` | API endpoint called before `POST /init`. | Call `POST /init` with a provider. |
| `503: System not initialized` (on webhook) | Channel message arrived before initialization. | Initialize the system first. The router sends "System is still initializing" to the user. |
| `WhatsApp enabled but missing access_token or phone_number_id` | Env vars not set or TOML has `enabled = true` but no credentials. | Set `WHATSAPP_ACCESS_TOKEN` and `WHATSAPP_PHONE_NUMBER_ID` env vars. |
| `Telegram enabled but missing bot_token` | Env var not set. | Set `TELEGRAM_BOT_TOKEN` env var. |
| `Admin endpoints require AIRRAG_API_KEY to be configured` | Tried to call `/admin/*` without setting `AIRRAG_API_KEY` env var. | Set `AIRRAG_API_KEY` in `.env`. |
| `403: Invalid API key` | Wrong API key in header. | Check `X-API-Key` header matches `AIRRAG_API_KEY`. |
| `429: Too many concurrent requests` | More than 5 simultaneous LLM requests. | Wait and retry. Controlled by `AIRRAG_MAX_CONCURRENT` (default 5). |
| `Connection refused` on Ollama calls | Ollama not running. | Start with `ollama serve`. |
| `Tool 'rag_search' failed: ...` | Embedder or vector store error. | Check GPU memory, LanceDB table integrity. |
| `WhatsApp webhook signature verification failed` | `WHATSAPP_APP_SECRET` is wrong or missing. | Verify the app secret matches Meta's dashboard. For local testing without signature verification, leave `WHATSAPP_APP_SECRET` empty -- the webhook skips verification when no secret is configured (line 94 of `webhook.py`). |
| `Failed to parse extraction JSON for chunk N` | LLM returned non-JSON in graph extraction. | Expected with smaller models. Extraction continues; failed chunks are skipped. |
| `Config validation failed: ...` | Invalid TOML config values. | Read the error message; it specifies which field is invalid. |
| `File too large. Maximum size: 500 MB` | Upload exceeds `AIRRAG_MAX_UPLOAD_MB`. | Increase via env var or split the file. |

### 6.2: Log Files to Check

AirRAG logs to stderr by default (Python logging). To capture logs to a file:

```bash
# API server with log file
uvicorn airrag.api.server:app --host 0.0.0.0 --port 8000 --log-level info 2>&1 | tee airrag_server.log

# Gradio UI with log file
python ui/app.py 2>&1 | tee airrag_ui.log
```

**Key log patterns to search for:**

```bash
# Check if initialization succeeded
grep "AirRAG-V2 starting up" airrag_server.log
grep "RAG pipeline initialized" airrag_server.log
grep "WhatsApp channel initialized" airrag_server.log
grep "Telegram bot polling started" airrag_server.log

# Check tool execution
grep "Tool call:" airrag_server.log
grep "Tool .* completed in" airrag_server.log
grep "Tool .* failed:" airrag_server.log

# Check channel message flow
grep "\[whatsapp\] Message from" airrag_server.log
grep "\[telegram\] Message from" airrag_server.log
grep "Sent WhatsApp message to" airrag_server.log
grep "Sent Telegram message" airrag_server.log

# Check permission denials
grep "permission" airrag_server.log
grep "Blocked download outside documents dir" airrag_server.log

# Check errors
grep "ERROR" airrag_server.log
grep "Failed to" airrag_server.log
grep "Unhandled exception" airrag_server.log
```

### 6.3: Database Tables to Inspect

**State database** (`data/state.db`):

```python
import sqlite3

conn = sqlite3.connect("data/state.db")
conn.row_factory = sqlite3.Row

# 1. Check all users
print("=== USERS ===")
for row in conn.execute("SELECT user_id, role, channel, channel_user_id, display_name, is_active FROM users"):
    print(dict(row))

# 2. Check document permissions
print("\n=== DOCUMENT PERMISSIONS ===")
for row in conn.execute("SELECT user_id, doc_id, can_download, granted_by, granted_at FROM document_permissions"):
    print(dict(row))

# 3. Check sessions
print("\n=== RECENT SESSIONS ===")
for row in conn.execute("SELECT session_id, user_id, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 10"):
    print(dict(row))

# 4. Check recent turns (last 20)
print("\n=== RECENT TURNS ===")
for row in conn.execute("SELECT session_id, role, substr(content, 1, 80) as content_preview, created_at FROM turns ORDER BY created_at DESC LIMIT 20"):
    print(dict(row))

# 5. Check memories
print("\n=== MEMORIES ===")
for row in conn.execute("SELECT memory_id, user_id, category, fact, confidence, is_active FROM memories WHERE is_active = 1 LIMIT 10"):
    print(dict(row))

conn.close()
```

**Knowledge database** (`data/knowledge.db`):

```python
import sqlite3

conn = sqlite3.connect("data/knowledge.db")
conn.row_factory = sqlite3.Row

# 1. Check indexed documents
print("=== DOCUMENTS ===")
for row in conn.execute("SELECT id, filename, file_type, num_pages, num_chunks, size_bytes FROM documents"):
    print(dict(row))

# 2. Check chunk count per document (metadata only -- chunks are in LanceDB)
print("\n=== CHUNKS PER DOCUMENT (from documents table) ===")
for row in conn.execute("SELECT id, filename, num_chunks FROM documents"):
    print(dict(row))

conn.close()

# 3. Inspect actual chunk vectors in LanceDB (not SQLite)
import lancedb
db = lancedb.connect("data/knowledge_lance")
print("\n=== LANCEDB TABLES ===")
print("Tables:", db.table_names())
for name in db.table_names():
    tbl = db.open_table(name)
    print(f"  {name}: {tbl.count_rows()} rows")
```

**Knowledge graph** (`data/knowledge_graph.json`):

```python
import json

try:
    with open("data/knowledge_graph.json") as f:
        data = json.load(f)
    print(f"Entities: {len(data.get('entities', {}))}")
    print(f"Relationships: {len(data.get('relationships', []))}")
except FileNotFoundError:
    print("No knowledge graph file found. Run entity extraction first.")
```

### 6.4: How to Verify Each Component Independently

**Embedder:**

```python
import sys
sys.path.insert(0, "src")
from airrag.index.embedder import create_embedder

emb = create_embedder("BAAI/bge-m3", device="auto")
print(f"Dimension: {emb.dimension}, Device: {emb.device}")
result = emb.embed_texts(["Hello world"])
print(f"Embedding shape: {result.shape}")  # Expected: (1, 1024)
```

**LLM Client (Ollama):**

```python
import asyncio, sys
sys.path.insert(0, "src")
from airrag.config import AirRAGConfig
from airrag.llm.client import LLMClient
from airrag.types import Message, Role

async def test():
    config = AirRAGConfig.from_toml("airrag.toml")
    config.llm.provider = "ollama"
    llm = LLMClient(config)
    await llm.initialize()
    print(f"Model: {llm.model_id}, Provider: {llm.provider}")
    resp = await llm.chat([Message(role=Role.USER, content="Say hello")])
    print(f"Response: {resp.content[:200]}")
    await llm.shutdown()

asyncio.run(test())
```

**Knowledge Store:**

```python
import sys
sys.path.insert(0, "src")
from airrag.store.knowledge_store import KnowledgeStore

ks = KnowledgeStore("data/knowledge.db")
ks.connect(embedding_dim=1024)
docs = ks.list_documents()
print(f"Documents: {len(docs)}")
for d in docs:
    print(f"  [{d.id}] {d.filename} ({d.num_pages}p, {d.num_chunks}c)")
chunks = ks.count_chunks()
print(f"Total chunks: {chunks}")
ks.close()
```

**State Store:**

```python
import sys
sys.path.insert(0, "src")
from airrag.store.state_store import StateStore

ss = StateStore("data/state.db")
ss.connect()
sessions = ss.list_sessions("admin")  # Gradio UI uses "admin" as user_id
print(f"Sessions for admin: {len(sessions)}")
for s in sessions[:5]:
    print(f"  {s.session_id}: {s.title}")
ss.close()
```

**WhatsApp Adapter (unit test):**

```python
import asyncio, sys
sys.path.insert(0, "src")
from airrag.channels.whatsapp.adapter import WhatsAppAdapter
from airrag.config import WhatsAppConfig

config = WhatsAppConfig(enabled=True, verify_token="test")
adapter = WhatsAppAdapter(config)

# Test message parsing
payload = {
    "entry": [{"changes": [{"value": {
        "messages": [{"from": "919999", "id": "wamid.1", "type": "text", "text": {"body": "Hello"}}],
        "contacts": [{"profile": {"name": "Test"}, "wa_id": "919999"}]
    }}]}]
}

msg = asyncio.run(adapter.parse_incoming(payload))
print(f"Sender: {msg.sender_id}, Text: {msg.text}, Type: {msg.message_type}")
# Expected: Sender: 919999, Text: Hello, Type: MessageType.TEXT
```

**Telegram Adapter (unit test):**

```python
import asyncio, sys
sys.path.insert(0, "src")
from airrag.channels.telegram.adapter import TelegramAdapter
from airrag.config import TelegramConfig

config = TelegramConfig(enabled=True, bot_token="fake:token")
adapter = TelegramAdapter(config)

payload = {
    "update_id": 123,
    "message": {
        "message_id": 456,
        "from": {"id": 789, "first_name": "John"},
        "chat": {"id": 789},
        "text": "Hello from Telegram"
    }
}

msg = asyncio.run(adapter.parse_incoming(payload))
print(f"Sender: {msg.sender_id}, Text: {msg.text}, Channel: {msg.channel}")
# Expected: Sender: 789, Text: Hello from Telegram, Channel: telegram
```

**Permission System:**

```python
import sys
sys.path.insert(0, "src")
from airrag.auth.models import Role, User
from airrag.auth.permissions import can_download, can_upload, can_manage_users

# Employee without permission
employee = User(user_id="emp1", role=Role.EMPLOYEE)
print(f"Employee can_download (no perm): {can_download(employee, False)}")  # False
print(f"Employee can_download (with perm): {can_download(employee, True)}")  # True
print(f"Employee can_upload: {can_upload(employee)}")  # False

# Admin
admin = User(user_id="admin1", role=Role.ADMIN)
print(f"Admin can_download (no explicit perm): {can_download(admin, False)}")  # True (admin bypasses)
print(f"Admin can_upload: {can_upload(admin)}")  # True
print(f"Admin can_manage_users: {can_manage_users(admin)}")  # True
```

**Path Validation (security):**

```python
import sys
sys.path.insert(0, "src")
from airrag.channels.base import validate_download_path

# Valid path (within documents dir)
print(validate_download_path("data/documents/test.pdf", "data/documents"))  # True

# Path traversal attack
print(validate_download_path("data/documents/../../etc/passwd", "data/documents"))  # False

# Absolute path outside base
print(validate_download_path("/etc/passwd", "data/documents"))  # False
```

**Voice Pipeline (if installed):**

```python
import asyncio, sys
sys.path.insert(0, "src")

try:
    from airrag.voice.pipeline import process_voice_message, generate_voice_reply, cleanup_audio
    print("Voice pipeline: available")

    # Test TTS only (does not require a model download)
    async def test_tts():
        path = await generate_voice_reply("Hello, this is a test.", language="en")
        print(f"TTS output: {path}")
        import os
        print(f"File size: {os.path.getsize(path)} bytes")
        cleanup_audio(path)
        print("Cleanup done")

    asyncio.run(test_tts())
except ImportError as e:
    print(f"Voice pipeline: NOT available ({e})")
```

---

### Quick Reference: All API Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | `/health` | None | Health check |
| POST | `/init` | API Key | Initialize system |
| POST | `/chat` | API Key | Send message, get response |
| WS | `/ws/chat` | None | WebSocket streaming chat |
| POST | `/documents/upload` | API Key | Upload and index document |
| GET | `/documents` | API Key | List indexed documents |
| DELETE | `/documents/{doc_id}` | API Key | Delete a document |
| GET | `/documents/{doc_id}/download` | API Key | Download document file |
| GET | `/sessions` | API Key | List sessions |
| POST | `/sessions` | API Key | Create session |
| DELETE | `/sessions/{session_id}` | API Key | Delete session |
| POST | `/sessions/cleanup` | API Key | Cleanup old sessions |
| GET | `/memories` | API Key | List memories |
| DELETE | `/memories/{memory_id}` | API Key | Deactivate memory |
| GET | `/admin/users/{user_id}` | API Key + Admin gate | Get user info |
| PUT | `/admin/users/{user_id}/role` | API Key + Admin gate | Update user role |
| POST | `/admin/permissions/grant` | API Key + Admin gate | Grant download permission |
| POST | `/admin/permissions/revoke` | API Key + Admin gate | Revoke download permission |
| GET | `/admin/users/{user_id}/permissions` | API Key + Admin gate | List user permissions |
| GET | `/webhooks/whatsapp` | Verify token | WhatsApp webhook verification |
| POST | `/webhooks/whatsapp` | Signature (optional) | WhatsApp incoming messages |
| POST | `/webhooks/telegram` | None | Telegram incoming updates |

**Recommended startup**: Use `python run.py --provider ollama --api-port 8001` to start the full system (Telegram polling + Gradio UI + REST API + shared engine) in a single process. See Section 1.7 Option D for details.

---

### Relevant Source Files

All paths are absolute from the project root `A:\ML_WORK\ML_WORK\AirRag-v2`:

- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\config.py` -- WhatsAppConfig, TelegramConfig, all configuration dataclasses
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\api\server.py` -- FastAPI app, all endpoints, channel initialization, API key middleware
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\api\models.py` -- Pydantic request/response models
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\app.py` -- ApplicationContext, tool registration, pipeline init
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\base.py` -- ChannelAdapter ABC, IncomingMessage, validate_download_path, split_text
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\router.py` -- MessageRouter, message routing, voice handling, document upload, `[DOWNLOAD:]` detection
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\whatsapp\webhook.py` -- WhatsApp webhook endpoints, signature verification, deduplication
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\whatsapp\adapter.py` -- WhatsApp message parsing, send methods, media download/upload
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\telegram\webhook.py` -- Telegram webhook endpoint, deduplication
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\telegram\adapter.py` -- Telegram message parsing, send methods, media download
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\conversation\engine.py` -- ConversationEngine, ReAct loop, tool execution, `_execute_tool` with `_user_id` injection, `[UNCERTAIN]` stripping
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\conversation\context.py` -- DEFAULT_SYSTEM_PROMPT, multilingual instructions, `{tools_list}` injection
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\tools\document_lookup.py` -- document search, permission check, `[DOWNLOAD:]` markers
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\tools\graph_search.py` -- entity search, neighbor traversal, graph stats
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\auth\models.py` -- Role enum, User dataclass, DocumentPermission
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\auth\permissions.py` -- can_download, can_upload, can_manage_users pure logic
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\store\state_store.py` -- SQLite state: users, sessions, turns, memories, document_permissions, get_or_create_user
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\voice\asr.py` -- WhisperASR with thread-safe lazy loading
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\voice\tts.py` -- EdgeTTS with language-specific voice selection
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\voice\pipeline.py` -- process_voice_message, generate_voice_reply
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\graph\store.py` -- GraphStore with networkx, JSON persistence
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\graph\extractor.py` -- LLM-based entity extraction, cost warnings
- `A:\ML_WORK\ML_WORK\AirRag-v2\ui\app.py` -- Gradio UI, persistent event loop, chat handlers
- `A:\ML_WORK\ML_WORK\AirRag-v2\run.py` -- Unified launcher (Telegram polling + Gradio UI + shared engine)
- `A:\ML_WORK\ML_WORK\AirRag-v2\src\airrag\channels\telegram\polling.py` -- Telegram polling bot (primary mode, no webhook needed)
- `A:\ML_WORK\ML_WORK\AirRag-v2\airrag.toml` -- TOML configuration file