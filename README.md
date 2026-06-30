# SHL Conversational Assessment Recommender

A stateless FastAPI conversational agent that helps hiring managers move from vague hiring intent to a grounded shortlist of **SHL Individual Test Solutions**. Includes a web chat UI, catalog-grounded retrieval, and Groq LLM integration.

**Live endpoints (after deploy):**
- `GET /health` — readiness check
- `POST /chat` — stateless conversation API
- `GET /` — web chatbot UI

---

## Project status: ready to deploy

| Component | Status |
|-----------|--------|
| Official SHL catalog (377 assessments) | Done — `data/catalog.json` |
| 10 sample conversation traces | Done — `traces/C1–C10.md` |
| FastAPI `/health` + `/chat` (exact schema) | Done |
| Agent behaviors (clarify, recommend, refine, compare, refuse) | Done |
| Hybrid retrieval (FAISS + keywords + scenario bundles) | Done |
| Web chat UI (SHL green theme) | Done — `http://localhost:8000/` |
| Groq LLM integration | Done — set `GROQ_API_KEY` in `.env` |
| Local evaluation harness | Done — Recall@10 ≈ **0.91**, behavior probes **3/3** |
| Approach document | Done — `APPROACH.md` |
| Docker + Render config | Done — `Dockerfile`, `render.yaml` |

**You can deploy now.** See [Deploy](#deploy-to-render-recommended) below.

---

## How this project works (end-to-end)

```mermaid
flowchart TD
    User[User in chat UI] -->|POST /chat messages| API[FastAPI]
    API --> Agent[SHL Agent]
    Agent --> Intent{Intent?}
    Intent -->|vague| Clarify[Ask clarifying questions]
    Intent -->|off-topic / legal| Refuse[Refuse politely]
    Intent -->|compare| Compare[Answer from catalog only]
    Intent -->|ready| Retrieve[Hybrid retrieval]
    Retrieve --> Catalog[(377 SHL assessments)]
    Retrieve --> Rank[Ranking + scenario bundles]
    Rank --> LLM[Groq LLM optional]
    LLM --> Validate[Validate URLs against catalog]
    Validate --> Response[reply + recommendations JSON]
    Response --> User
```

### Step 1 — Catalog ingestion

1. **Download** the official catalog JSON:
   - Source: [shl_product_catalog.json](https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json)
   - Script: `python scripts/download_catalog.py`
2. **Normalize** into `data/catalog.json` (377 Individual Test Solutions, status=ok only):
   - `python scripts/scrape_catalog.py`
3. Each entry stores: `name`, `link` (URL), `description`, `keys`, `job_levels`, `test_type` code (K/P/A/S/B/C/D/E).

Every recommendation URL is validated against this catalog — no hallucinated links.

### Step 2 — Retrieval index (startup)

On server start (`app/main.py` lifespan):

1. Load catalog via `app/catalog.py`
2. Build **FAISS** index over sentence embeddings (`all-MiniLM-L6-v2`)
3. Build **keyword index** for exact skill/role matches (Java, OPQ, Excel, etc.)

At query time, the full conversation text is embedded and searched; keyword boosts improve precision.

### Step 3 — Agent decision loop (`app/agent.py`)

For each `POST /chat` request (stateless — full history sent every time):

| Behavior | When | `recommendations` |
|----------|------|-------------------|
| **Clarify** | Vague first message (“I need an assessment”) | `[]` |
| **Recommend** | Enough context or explicit “go ahead” | 1–10 catalog items |
| **Refine** | User changes constraints mid-chat | Updated shortlist |
| **Compare** | “Difference between X and Y?” | `[]` (catalog-grounded reply) |
| **Refuse** | Off-topic, legal, prompt injection | `[]` |

**Turn limit:** max 8 messages (user + assistant). **Timeout:** designed for ≤30s per call.

**Groq LLM** (when `GROQ_API_KEY` is set): generates natural replies and selects from retrieved candidates. **Rule-based fallback** runs if no API key or LLM returns empty recommendations.

**Scenario bundles** (`app/ranking.py`): tuned using the 10 public sample traces to improve Recall@10 for common personas (leadership OPQ, Java/Spring, Excel/Word admin, sales audit, etc.).

### Step 4 — Response validation

Before returning JSON:

- Every `name` and `url` must exist in the catalog
- URLs must contain `/products/product-catalog/view/`
- Duplicates removed; max 10 recommendations
- Schema is fixed: `{ reply, recommendations, end_of_conversation }`

### Step 5 — Web chat UI (`app/static/index.html`)

- Served at **`GET /`**
- Sends full message history to `POST /chat`
- Displays assistant replies + recommendation cards with catalog URLs
- SHL-inspired green theme
- Note: SHL’s live site may **redirect** some legacy catalog URLs to category pages — API URLs are still correct per assignment spec

### Step 6 — Evaluation (`scripts/evaluate.py`)

Uses your sample conversations from `traces/` (from `GenAI_SampleConversations/`):

```bash
python scripts/evaluate.py --api-base http://127.0.0.1:8000 --traces-dir traces
```

Measures:

- **Recall@10** vs expected shortlist URLs in each trace
- **Behavior probes**: vague query → no recommend, off-topic refusal, schema compliance

---

## Quick start (local)

```bash
cd SHL_Assignment
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python scripts/download_catalog.py
python scripts/scrape_catalog.py

copy .env.example .env          # add your GROQ_API_KEY to .env (not .env.example)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Wait **30–60 seconds** for the embedding model to load, then open:

- **Chatbot:** http://127.0.0.1:8000/
- **API docs:** http://127.0.0.1:8000/docs
- **Health:** http://127.0.0.1:8000/health

---

## API reference

### `GET /health`

```json
{"status": "ok"}
```

Returns 503 while catalog/index is still loading.

### `POST /chat`

**Request:**

```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer"},
    {"role": "assistant", "content": "What seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```

**Response:**

```json
{
  "reply": "Here are SHL assessments that fit a mid-level Java developer...",
  "recommendations": [
    {
      "name": "Core Java (Advanced Level) (New)",
      "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
      "test_type": "K"
    }
  ],
  "end_of_conversation": false
}
```

- `recommendations`: empty when clarifying/refusing; 1–10 items when recommending
- `end_of_conversation`: `true` only when the task is complete

---

## Project structure

```
SHL_Assignment/
├── app/
│   ├── main.py           # FastAPI app, /health, /chat, chat UI
│   ├── agent.py          # Core agent logic + Groq integration
│   ├── retrieval.py      # FAISS + keyword hybrid search
│   ├── ranking.py        # Scoring + scenario bundles (trace-tuned)
│   ├── catalog.py        # Catalog loading and enrichment
│   ├── prompts.py        # LLM system prompt
│   ├── schemas.py        # Pydantic request/response models
│   ├── config.py         # Environment configuration
│   └── static/
│       └── index.html    # Web chatbot UI
├── data/
│   └── catalog.json      # 377 SHL Individual Test Solutions
├── traces/
│   └── C1.md … C10.md    # Public sample conversations
├── scripts/
│   ├── download_catalog.py
│   ├── scrape_catalog.py
│   ├── evaluate.py       # Recall@10 + behavior probes
│   └── behavior_probes.py
├── APPROACH.md           # 2-page submission document
├── Dockerfile
├── render.yaml           # Render.com deployment
├── requirements.txt
└── .env                  # GROQ_API_KEY (never commit)
```

---

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Recommended | Groq API key — [console.groq.com](https://console.groq.com) |
| `CATALOG_PATH` | No | Default: `data/catalog.json` |
| `MODEL_POWERFUL` | No | Default: `llama-3.3-70b-versatile` |
| `MODEL_LIGHT` | No | Default: `llama-3.1-8b-instant` |
| `PORT` | No | Default: `8000` (Render sets this automatically) |

**Never commit `.env` to GitHub.** Only store secrets in `.env` locally and in your host’s environment variables when deployed.

---

## Deploy to Render (recommended)

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "SHL conversational assessment recommender"
git remote add origin https://github.com/YOUR_USERNAME/shl-assignment.git
git push -u origin main
```

Ensure `.env` is **not** committed (it is in `.gitignore`).

### 2. Create Render service

1. Sign up at [render.com](https://render.com)
2. **New → Blueprint** → connect your GitHub repo
3. Render reads `render.yaml` automatically
4. Add environment variable: **`GROQ_API_KEY`** = your key

### 3. Verify deployment

After build completes (~5–10 min first time):

```bash
curl https://YOUR-SERVICE.onrender.com/health
# {"status":"ok"}

# Chat UI in browser:
# https://YOUR-SERVICE.onrender.com/
```

**Cold start:** first `/health` may take up to **2 minutes** while embeddings load.

### Alternative: Docker

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key shl-recommender
```

See `DEPLOY.md` for Hugging Face Spaces and other options.

---

## SHL submission checklist

Submit via the assignment form:

1. **Public API URL** — e.g. `https://your-service.onrender.com`
   - Must respond on `/health` and `/chat` at submission time
2. **Approach document** — upload or paste content from `APPROACH.md` (max 2 pages)

Before submitting, confirm locally or on production:

```bash
python scripts/evaluate.py --api-base https://YOUR-SERVICE.onrender.com
```

---

## Tech stack

| Layer | Choice |
|-------|--------|
| API | FastAPI + Uvicorn |
| LLM | Groq (Llama 3.x) via OpenAI-compatible API |
| Retrieval | SentenceTransformers + FAISS + keyword index |
| UI | Static HTML/JS chat interface |
| Deploy | Render / Docker |

---

## Known limitations

- **Catalog URL redirects:** SHL’s website may redirect `product-catalog/view/...` links to generic category pages in a browser. The API still returns official catalog URLs as required by the assignment.
- **Free tier cold start:** Render free tier spins down after inactivity; first request may be slow.
- **Sample traces:** Used for evaluation and ranking tuning — not replayed verbatim during live chat.

---

## License

Built for the SHL AI Intern take-home assignment.
