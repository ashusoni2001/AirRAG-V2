# AirRAG-V2: End-to-End Testing Guide

## Test Environment Setup

### Prerequisites
- conda env `openrag` activated
- Ollama running with `qwen3.5:4b` pulled
- Test PDFs in `A:\ML_WORK\ML_WORK\Data_for_AirRag\`:
  - `jane-eyre-charlotte-bronte.pdf` (813 pages, 2.4MB — Victorian novel)
  - `Hands on Machine Learning with Scikit Learn and TensorFlow.pdf` (564 pages, 7.1MB — ML textbook)
  - `testing.pdf` (1082 pages, 32MB — KORG Pa1000 synthesizer manual)

### Clean Start
```bash
# Delete old data for a fresh test
rm -rf A:\ML_WORK\ML_WORK\AirRag-v2\data

# Start UI
conda activate openrag
cd A:\ML_WORK\ML_WORK\AirRag-v2
python ui/app.py
```
Open **http://localhost:7860**

---

## Step 1: Initialize the System

1. In the left sidebar, select **`ollama`** from the **LLM Provider** dropdown
2. Click **Initialize**
3. **Wait ~35 seconds** (first time loads the embedding model onto GPU)
4. **Verify:** Status box should show:
   - `Provider: ollama / qwen3.5:4b`
   - `capabilities=[tools, streaming]`
   - `Tools: rag_search, analyze_data, memory_recall, ask_clarification`

---

## Step 2: Ingest Documents

Upload each PDF one at a time. Choose parser based on document type.

### 2A: Jane Eyre (text-only — use pdfplumber)
1. Click the file upload area → select `jane-eyre-charlotte-bronte.pdf`
2. Set **Document Parser** to `pdfplumber (Text-only, Faster)`
3. Click **Index Document**
4. **Expected:** ~80-100 seconds, ~697 chunks, 813 pages
5. Verify in doc list: `jane-eyre-charlotte-bronte.pdf (pdf) — 697 chunks, 813 pages`

### 2B: ML Book (tables + code — use Docling)
1. Upload `Hands on Machine Learning with Scikit Learn and TensorFlow.pdf`
2. Set **Document Parser** to `Docling (OCR + Tables + Structure)`
3. Click **Index Document**
4. **Expected:** ~160-200 seconds, ~1200+ chunks, tables and code blocks extracted
5. Verify chunk count is higher than Jane Eyre (Docling extracts more structured elements)

### 2C: KORG Manual (images + tables — use Auto or Docling)
1. Upload `testing.pdf`
2. Set **Document Parser** to `Auto-Select` (should route to Docling since 60% complex pages)
3. Click **Index Document**
4. **Warning:** With OCR enabled this can take 30+ minutes. To speed up, use `pdfplumber` instead (~10 min)
5. **Expected:** ~800-1200 chunks depending on parser

After all 3 are ingested, click **Refresh Doc List** to confirm all 3 appear.

---

## Step 3: RAG Search Tests (rag_search tool)

These questions have specific answers in the documents. The system should call `rag_search` and return accurate answers with citation markers [1], [2], etc.

### Jane Eyre Questions

**Q1: Cross-chapter inference**
```
What punishment does Mrs. Reed impose on young Jane, and how does this event connect to Jane's later fear when locked in the room?
```
**Expected answer must mention:** The red-room at Gateshead, Jane being locked in by Mrs. Reed as punishment, Jane's terror about Mr. Reed's ghost, and her subsequent fit/illness.

**Q2: Character relationship detail**
```
What is the nature of the relationship between Jane and Helen Burns at Lowood, and what happens to Helen?
```
**Expected answer must mention:** Helen Burns is Jane's close friend at Lowood school, she teaches Jane about patience and endurance, Helen dies of consumption (tuberculosis) in Jane's arms.

**Q3: Specific plot detail**
```
What secret about Rochester is revealed on Jane's wedding day, and who reveals it?
```
**Expected answer must mention:** Rochester is already married to Bertha Mason, this is revealed at the altar by Mr. Briggs (solicitor) and Richard Mason (Bertha's brother). Bertha is kept in the attic of Thornfield Hall.

**Q4: Thematic analysis**
```
How does Jane's inheritance from her uncle John Eyre change her circumstances, and what does she do with the money?
```
**Expected answer must mention:** Jane inherits £20,000 from her uncle. She divides it equally with her cousins (St. John, Diana, and Mary Rivers), keeping £5,000 for herself.

**Q5: Ending details**
```
What is Rochester's physical condition when Jane returns to him, and where do they reunite?
```
**Expected answer must mention:** Rochester is blind and has lost a hand in the fire at Thornfield. They reunite at Ferndean Manor. Rochester eventually regains sight in one eye.

---

### Machine Learning Book Questions

**Q6: Technical definition**
```
What is the difference between batch learning and online learning according to the book? Give specific examples.
```
**Expected answer must mention:** Batch learning trains on all data at once (cannot learn incrementally), online learning trains on mini-batches sequentially. Example: stock price prediction uses online learning.

**Q7: Algorithm specifics**
```
What regularization techniques does the book describe for preventing overfitting in linear regression, and what are their mathematical differences?
```
**Expected answer must mention:** Ridge Regression (L2 penalty — adds squared weights), Lasso Regression (L1 penalty — adds absolute weights, can zero out features), Elastic Net (combines L1 and L2).

**Q8: Code-level detail**
```
How does the book recommend creating a test set for the California housing dataset, and why is random splitting problematic?
```
**Expected answer must mention:** Use stratified sampling based on median income categories, random splitting can introduce sampling bias, use `StratifiedShuffleSplit` from scikit-learn.

**Q9: Architecture question**
```
What is the vanishing gradient problem in deep neural networks, and what solutions does the book propose?
```
**Expected answer must mention:** Gradients shrink as they backpropagate through layers, making lower layers train very slowly. Solutions: He initialization, nonsaturating activation functions (ReLU, ELU), Batch Normalization, gradient clipping.

**Q10: Framework comparison**
```
How does the book describe TensorFlow's computation graph approach, and what are its advantages?
```
**Expected answer must mention:** TensorFlow defines a graph of computations first (construction phase), then executes it in a session (execution phase). Advantages: automatic differentiation, parallel execution, distributed computing, optimization of the graph.

---

### KORG Pa1000 Manual Questions

**Q11: Specific feature lookup**
```
How do you split the keyboard on the Pa1000, and what are the Upper and Lower parts used for?
```
**Expected answer must mention:** Press the SPLIT button on the control panel, keyboard divides into Lower (left hand) and Upper (right hand). Lower plays accompaniment/bass, Upper plays melody/lead sounds.

**Q12: Technical specifications**
```
What are the MIDI channel assignments in the Pa1000's default configuration?
```
**Expected answer must mention:** Channel-specific assignments for Player 1 tracks 1-8, Player 2 tracks, Global Control channel. Should reference the MIDI channel table.

**Q13: Workflow question**
```
How do you record a new Style on the Pa1000, and what are the key steps involved?
```
**Expected answer must mention:** Style Record mode, selecting Style Elements (variations, intros, endings), recording Chord Variations, selecting tracks (Drum, Bass, Acc1-5), quantize settings.

**Q14: Effect parameters**
```
Describe the Stereo Dynamic Delay effect on the Pa1000 and how it differs from a standard delay.
```
**Expected answer must mention:** Controls delay level based on input signal level, acts as a ducking delay — applies delay only at high velocity or when volume is low. Has parameters for Feedback, Spread, High Damp, Low Damp.

**Q15: Sound program lookup**
```
What CC (Control Change) values are needed to select the "Pro Dyno EP" electric piano sound?
```
**Expected answer must mention:** CC00=121, CC32=5, PC=4 (from the Musical Resources sound table).

---

## Step 4: Analysis Tool Tests (analyze_data tool)

These should trigger the `analyze_data` tool. Look for `Tools used: analyze_data(...)` in the response.

**Q16: Comparison request**
```
Compare the different types of Machine Learning systems described in the ML book. Present as a table.
```
**Expected:** Markdown table with supervised/unsupervised/semi-supervised/reinforcement learning, batch/online, instance-based/model-based.

**Q17: Cross-document analysis**
```
Summarize all the documents in my knowledge base. What topics does each cover?
```
**Expected:** Should identify Jane Eyre (Victorian novel), ML book (machine learning textbook), KORG manual (synthesizer manual).

---

## Step 5: Clarification Tool Test (ask_clarification tool)

These vague queries should trigger the agent to ask for clarification instead of guessing.

**Q18: Ambiguous query**
```
Tell me about the model
```
**Expected:** Agent should ask "Which model? Do you mean: (1) a machine learning model from the ML book, (2) the KORG Pa1000 instrument model, or (3) something else?"

**Q19: Too broad**
```
How do I use it?
```
**Expected:** Agent should ask for clarification about what "it" refers to — the Pa1000 keyboard, a scikit-learn algorithm, etc.

---

## Step 6: Self-Reflection Test

These test whether the agent retries when it can't find good results.

**Q20: Information not in documents**
```
What is the current stock price of Apple Inc?
```
**Expected:** Agent searches, finds nothing relevant, reflection triggers, retries, then clearly states this information is not in the knowledge base.

**Q21: Misspelled/unusual query**
```
What is the baysian optimzation technique for hyperparamter tuning?
```
**Expected:** Despite misspellings, agent should find relevant content about Bayesian optimization or hyperparameter tuning from the ML book. Self-reflection may trigger to refine the search.

---

## Step 7: Memory Tests

### 7A: Create memories
1. In a chat, type:
```
My name is Ashu. I am a Machine Learning engineer interested in NLP and I own a KORG Pa1000 keyboard. My budget for equipment is $2000.
```
2. Ask a follow-up question: `What keyboard sounds do you recommend for jazz?`
3. Ask another: `Which ML algorithms work best for text classification?`

### 7B: Verify memory extraction
1. Click **Refresh Memories** in the sidebar
2. **Expected memories stored:**
   - [entity] Name is Ashu
   - [preference] Interested in NLP / Machine Learning
   - [entity] Owns a KORG Pa1000
   - [preference/decision] Budget is $2000

### 7C: Cross-session recall
1. Click **New Session**
2. Ask:
```
What do you remember about me?
```
3. **Expected:** Agent uses `memory_recall` tool, retrieves facts about name, interests, keyboard ownership, budget.

4. Ask:
```
Based on what you know about my interests, what chapters from the ML book should I focus on?
```
5. **Expected:** Agent combines memory (NLP interest) with RAG search (ML book chapters) to recommend NLP/text-related chapters.

---

## Step 8: Session Management Tests

1. **Create sessions:** Verify New Session button creates a fresh session
2. **Load session:** Copy a session ID from the session list, paste it, click Load Session — chat history should restore
3. **Delete session:** Click Delete Session — session should be removed from the list

---

## Step 9: Multi-Parser Comparison Test

This tests that different parsers produce different results for the same document.

1. Delete `data/` directory, restart UI, re-initialize
2. Upload `testing.pdf` (KORG manual) with **pdfplumber** → note chunk count
3. Delete `data/`, restart, re-initialize
4. Upload `testing.pdf` with **Docling** → note chunk count
5. **Expected:** Docling produces more chunks (extracts tables separately), pdfplumber produces fewer but faster

---

## Step 10: API Tests (Optional)

Start the API server in a separate terminal:
```bash
conda activate openrag
cd A:\ML_WORK\ML_WORK\AirRag-v2
python -m uvicorn airrag.api.server:app --host 0.0.0.0 --port 8000
```

### Swagger UI
Open **http://localhost:8000/docs** — interactive API documentation with try-it-out buttons.

### curl tests
```bash
# Health check
curl http://localhost:8000/health

# Initialize
curl -X POST http://localhost:8000/init -H "Content-Type: application/json" -d "{\"provider\": \"ollama\"}"

# Chat
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"message\": \"What is Jane Eyre about?\", \"user_id\": \"ashu\"}"

# List documents
curl http://localhost:8000/documents

# List sessions
curl http://localhost:8000/sessions?user_id=ashu

# List memories
curl http://localhost:8000/memories?user_id=ashu
```

---

## Pass/Fail Criteria

| Test | Pass Criteria |
|------|--------------|
| Initialize | Status shows correct provider, model, 4 tools |
| Document ingestion | All 3 PDFs indexed, chunk counts reasonable |
| RAG search (Q1-Q15) | Correct factual answers with citation markers [1][2] |
| Analysis (Q16-Q17) | Markdown table in response, analyze_data tool triggered |
| Clarification (Q18-Q19) | Agent asks follow-up instead of guessing |
| Self-reflection (Q20-Q21) | Agent retries or clearly states info not found |
| Memory creation (7A-7B) | Memories appear in sidebar after refresh |
| Memory recall (7C) | Facts recalled in new session |
| Session management (8) | Create/load/delete all work correctly |
| API endpoints (10) | All endpoints return valid JSON responses |

---

## Known Limitations

- **Docling with OCR is slow** (~35+ min for 1082-page PDF with images). Use pdfplumber for faster testing.
- **Small local models** (qwen3.5:4b) may struggle with complex multi-tool reasoning. Cloud providers (OpenAI/Anthropic) will produce better results.
- **First initialization takes ~35s** due to embedding model loading onto GPU. Subsequent provider switches are faster.
- **Memory extraction requires LLM calls** — with local models, extracted memories may be less precise.
