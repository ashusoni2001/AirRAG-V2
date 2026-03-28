# WhatsApp Business Cloud API — Setup & E2E Testing Guide

**Verified against Meta docs as of March 2026**
**API Version: v21.0**

---

## Part 1: Create Meta Business Account & App

### Step 1.1: Meta Business Account

1. Go to **https://business.facebook.com**
2. Create a Meta Business account (or use an existing one)
3. You need this because WhatsApp Business API is tied to a Meta Business account, not a personal Facebook account

### Step 1.2: Register as Meta Developer

1. Go to **https://developers.facebook.com**
2. Click **"Get Started"** or **"My Apps"**
3. If prompted, register as a developer (accept terms)

### Step 1.3: Create a Meta App

1. Go to **https://developers.facebook.com/apps/**
2. Click **"Create App"**
3. **Use case:** Select **"Other"** → then **"Business"** type
   - OR select **"Connect with customers through WhatsApp"** if that option appears
4. **App name:** `AirRAG` (or anything you want)
5. **Business Account:** Select your Meta Business account from Step 1.1
6. Click **"Create App"**

### Step 1.4: Add WhatsApp to Your App

1. In your app dashboard, scroll to **"Add products to your app"**
2. Find **WhatsApp** → click **"Set up"**
3. You'll be redirected to **WhatsApp > Getting Started** page

---

## Part 2: Get Your Credentials

On the **WhatsApp > Getting Started** page, you'll find:

### 2.1: Test Phone Number (FROM number)

- Meta provides a **free test phone number** you can send FROM
- This is the business number that users will message
- It's displayed under **"From"** on the Getting Started page
- **Note:** This is NOT your personal number — it's Meta's test number assigned to your app

### 2.2: Phone Number ID

- Displayed directly below the test phone number
- Looks like: `123456789012345`
- **Copy this** — you need it for the API calls

### 2.3: Access Token (Temporary)

- On the same page, find **"Temporary access token"**
- Click **"Generate"** to create one
- **WARNING:** This token expires in 24 hours. For production, you'll need a permanent System User token.
- **Copy this** — it's your `WHATSAPP_ACCESS_TOKEN`

### 2.4: App Secret

1. Go to **App Settings** → **Basic** (left sidebar)
2. Find **"App Secret"** → click **"Show"**
3. **Copy this** — it's your `WHATSAPP_APP_SECRET` (used for webhook signature verification)

### 2.5: Add Test Recipient Numbers

You can only send messages to **pre-verified phone numbers** during development:

1. On the Getting Started page, under **"To"** → click **"Manage phone number list"**
2. Click **"Add phone number"**
3. Enter your personal WhatsApp number (with country code, e.g., `+91 98765 43210`)
4. Meta sends a verification code to that number via WhatsApp
5. Enter the code to verify
6. You can add up to **5 test recipient numbers**

---

## Part 3: Configure AirRAG

### 3.1: Set Environment Variables

Open the terminal where you'll run the AirRAG server:

```bash
# Windows PowerShell
$env:WHATSAPP_ACCESS_TOKEN = "EAAxxxxxxx..."          # from Step 2.3
$env:WHATSAPP_PHONE_NUMBER_ID = "123456789012345"      # from Step 2.2
$env:WHATSAPP_VERIFY_TOKEN = "airrag_verify_2026"      # YOU choose this — any random string
$env:WHATSAPP_APP_SECRET = "abcdef123456..."            # from Step 2.4
$env:AIRRAG_API_KEY = "my-secret-api-key"               # YOU choose this — protects your API

# Windows CMD
set WHATSAPP_ACCESS_TOKEN=EAAxxxxxxx...
set WHATSAPP_PHONE_NUMBER_ID=123456789012345
set WHATSAPP_VERIFY_TOKEN=airrag_verify_2026
set WHATSAPP_APP_SECRET=abcdef123456...
set AIRRAG_API_KEY=my-secret-api-key

# Linux/Mac
export WHATSAPP_ACCESS_TOKEN="EAAxxxxxxx..."
export WHATSAPP_PHONE_NUMBER_ID="123456789012345"
export WHATSAPP_VERIFY_TOKEN="airrag_verify_2026"
export WHATSAPP_APP_SECRET="abcdef123456..."
export AIRRAG_API_KEY="my-secret-api-key"
```

### 3.2: Update airrag.toml

Add this section to your `airrag.toml`:

```toml
[whatsapp]
enabled = true
```

That's all — the secrets come from environment variables, not the config file.

---

## Part 4: Expose Your Server (ngrok)

Meta needs a **public HTTPS URL** to send webhooks to your local machine.

### 4.1: Install ngrok

```bash
# Option A: Download from https://ngrok.com/download
# Option B: Via pip
pip install pyngrok
```

Sign up for a free ngrok account at **https://ngrok.com** and get your auth token.

```bash
ngrok config add-authtoken YOUR_NGROK_AUTH_TOKEN
```

### 4.2: Start the Tunnel

```bash
ngrok http 8000
```

You'll see output like:
```
Forwarding  https://a1b2c3d4.ngrok-free.app -> http://localhost:8000
```

**Copy the `https://...ngrok-free.app` URL.** Keep ngrok running.

---

## Part 5: Start AirRAG & Initialize

### 5.1: Start the Server

In a **separate terminal** (with env vars set from Step 3.1):

```bash
cd A:\ML_WORK\ML_WORK\AirRag-v2
conda activate openrag
python -m uvicorn airrag.api.server:app --host 0.0.0.0 --port 8000
```

### 5.2: Verify Server is Running

```bash
curl http://localhost:8000/health
```

Expected: `{"status": "not_initialized", ...}`

### 5.3: Initialize the Engine

```bash
curl -X POST http://localhost:8000/init ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer my-secret-api-key" ^
  -d "{\"provider\": \"openai\"}"
```

Expected response includes `"tools": ["rag_search", "analyze_data", "document_lookup", ...]`

---

## Part 6: Configure Meta Webhook

### 6.1: Set Webhook URL in Meta Dashboard

1. Go to your Meta App → **WhatsApp** → **Configuration** (left sidebar)
2. Under **Webhook**, click **"Edit"**
3. Fill in:
   - **Callback URL:** `https://a1b2c3d4.ngrok-free.app/webhooks/whatsapp`
   - **Verify token:** `airrag_verify_2026` (must match your `WHATSAPP_VERIFY_TOKEN` env var exactly)
4. Click **"Verify and Save"**

**What happens behind the scenes:**
```
Meta sends: GET https://a1b2c3d4.ngrok-free.app/webhooks/whatsapp
            ?hub.mode=subscribe
            &hub.verify_token=airrag_verify_2026
            &hub.challenge=1234567890

AirRAG responds: 200 OK, body: "1234567890"
Meta: "Verified" ✓
```

If it fails, check:
- ngrok is running and the URL matches
- `WHATSAPP_VERIFY_TOKEN` env var matches what you entered in Meta
- AirRAG server is running and `/init` was called

### 6.2: Subscribe to Message Events

After webhook verification succeeds:
1. On the same Configuration page, under **"Webhook fields"**
2. Click **"Manage"**
3. **Subscribe** to: `messages`
4. This tells Meta to forward incoming messages to your webhook

---

## Part 7: Send Your First Message & Test

### How the Message Flow Works

```
1. YOU open WhatsApp on your phone
2. YOU send a message to the META TEST NUMBER (shown in Getting Started page)
3. Meta receives it and POST's the webhook to your server
4. AirRAG processes it through the engine
5. AirRAG sends a reply via POST to Meta Graph API
6. YOU receive the reply on WhatsApp
```

**IMPORTANT:** You message the META TEST NUMBER, not your own number. The test number is the "From" number shown on the Getting Started page (e.g., `+1 555 XXX XXXX`).

### Test 1: Simple Greeting

**Send on WhatsApp:**
```
Hi, what can you do?
```

**Watch your server logs for:**
```
[whatsapp] Message from whatsapp_919876543210 (role=employee): Hi, what can you do?
```

**Expected reply on WhatsApp:** A conversational response explaining capabilities — no RAG search.

### Test 2: Document Question (RAG)

**Send:**
```
What topics does the ML handbook cover?
```

**Expected:** RAG search triggered, response with citations [1], [2], etc.

**Watch logs for:**
```
Tool call: rag_search({"query": "ML handbook topics"})
Tool 'rag_search' completed in X.XXs
```

### Test 3: Document Request (Permission Denied)

**Send:**
```
Send me the testing.pdf file
```

**Expected reply:** "I found testing.pdf but you don't have permission to download it. Contact your admin."

This happens because you're auto-registered as `employee` on first message.

### Test 4: Promote Yourself to Admin

```bash
# Find your user_id from server logs (e.g., whatsapp_919876543210)
curl -X PUT "http://localhost:8000/admin/users/whatsapp_919876543210/role" ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer my-secret-api-key" ^
  -d "{\"role\": \"admin\"}"
```

### Test 5: Retry Document Request (Admin)

**Send on WhatsApp:**
```
Send me the testing.pdf file
```

**Expected:** Document found → file sent as WhatsApp attachment

### Test 6: Session Continuity

**Send:**
```
What was my previous question?
```

**Expected:** Uses `conversation_history` tool, references your testing.pdf request.

### Test 7: Hindi / Multilingual

**Send:**
```
ML handbook mein kya topics hain?
```

**Expected:** Response in Hinglish, RAG search triggered.

### Test 8: Long Response Splitting

Ask a complex question that generates a long response (>4096 chars). Verify you receive multiple WhatsApp messages, split at paragraph or sentence boundaries.

---

## Part 8: Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Webhook verification fails | Verify token mismatch | Check `WHATSAPP_VERIFY_TOKEN` matches Meta dashboard exactly |
| Webhook verification fails | Server not reachable | Check ngrok is running, URL is correct, server is on port 8000 |
| Messages not arriving at server | Not subscribed to `messages` field | Go to WhatsApp > Configuration > Webhook fields > subscribe to `messages` |
| Messages arrive but no reply sent | Access token expired | Regenerate temporary token in Meta dashboard (expires every 24h) |
| Messages arrive but no reply sent | Engine not initialized | Call `POST /init` first |
| "System is still initializing" reply | Engine not initialized | Call `POST /init` with your LLM provider |
| "Not configured" reply | WhatsApp not enabled | Add `[whatsapp] enabled = true` to airrag.toml |
| 401 on admin API calls | Wrong API key | Check `AIRRAG_API_KEY` matches your `Authorization: Bearer` header |
| Document not sent as attachment | Upload failed | Check server logs for media upload errors, verify access token |

### Check Server Logs

All WhatsApp activity is logged:
```
[whatsapp] Message from <user_id>: <message text>
Sent WhatsApp message to <user_id>: text
WhatsApp send failed: <status_code> <error>
WhatsApp webhook signature verification failed
```

### Inspect Your User

```bash
curl "http://localhost:8000/admin/users/whatsapp_919876543210" ^
  -H "Authorization: Bearer my-secret-api-key"
```

### Check Permissions

```bash
curl "http://localhost:8000/admin/users/whatsapp_919876543210/permissions" ^
  -H "Authorization: Bearer my-secret-api-key"
```

---

## Part 9: Moving to Production

The test setup has limitations:
- Temporary access token expires every 24 hours
- Can only message 5 pre-verified numbers
- Meta test phone number (not your brand's number)

For production:
1. **Generate a permanent System User access token** (Meta Business Settings → System Users)
2. **Register your own phone number** (WhatsApp > Getting Started > "Add phone number")
3. **Complete Meta Business Verification** (takes 1-2 weeks)
4. **Replace ngrok with your real server URL** (your domain with SSL)
5. **Message limits increase** automatically as your quality rating improves (250 → 1K → 10K → 100K/day)

---

## API Reference (for debugging)

### Send a test message manually (bypass AirRAG)

```bash
curl -X POST "https://graph.facebook.com/v21.0/YOUR_PHONE_NUMBER_ID/messages" ^
  -H "Authorization: Bearer YOUR_ACCESS_TOKEN" ^
  -H "Content-Type: application/json" ^
  -d "{\"messaging_product\": \"whatsapp\", \"to\": \"919876543210\", \"type\": \"text\", \"text\": {\"body\": \"Hello from AirRAG!\"}}"
```

If this works but AirRAG doesn't send replies, the issue is in your code, not Meta's API.

### Incoming webhook payload structure

```json
{
  "object": "whatsapp_business_account",
  "entry": [{
    "changes": [{
      "field": "messages",
      "value": {
        "messages": [{
          "id": "wamid.xxx",
          "from": "919876543210",
          "timestamp": "1711234567",
          "type": "text",
          "text": {"body": "Hello"}
        }],
        "metadata": {
          "phone_number_id": "123456789012345"
        },
        "contacts": [{
          "profile": {"name": "Rahul"},
          "wa_id": "919876543210"
        }]
      }
    }]
  }]
}
```

### Status update payload (not a user message — AirRAG ignores these)

```json
{
  "object": "whatsapp_business_account",
  "entry": [{
    "changes": [{
      "field": "messages",
      "value": {
        "statuses": [{
          "id": "wamid.xxx",
          "status": "delivered",
          "timestamp": "1711234567"
        }]
      }
    }]
  }]
}
```

Sources:
- [WhatsApp Cloud API Get Started](https://developers.facebook.com/docs/whatsapp/cloud-api/get-started/)
- [WhatsApp Webhooks Setup](https://developers.facebook.com/docs/whatsapp/cloud-api/guides/set-up-webhooks/)
- [WhatsApp Cloud API Overview](https://developers.facebook.com/docs/whatsapp/cloud-api/)
- [WhatsApp Business API Integration Guide (dev.to)](https://dev.to/mongodb/whatsapp-business-api-webhook-integration-with-mongodb-3mjc)
