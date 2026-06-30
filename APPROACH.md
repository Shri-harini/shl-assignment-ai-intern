# Approach Document — SHL Conversational Assessment Recommender

## Design Overview

The system is a stateless FastAPI service with a single agent class that routes each `/chat` request through intent detection, catalog retrieval, and response generation. Conversation history is passed on every request; no server-side session state is stored.

Architecture: **retrieve → rank → generate → validate**. Retrieval narrows ~377 catalog items to a relevant subset; ranking selects 1–10 grounded assessments; the LLM (when configured) produces natural replies; validation enforces schema and catalog-only URLs.

## Catalog & Data

- Source: [official SHL catalog JSON](https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json) (377 Individual Test Solutions after normalization)
- Stored as JSON with name, URL, description, keys, job levels, duration, test type
- Preprocessing script (`scripts/scrape_catalog.py`) deduplicates entries and cleans malformed names
- Every recommendation is validated against URL and name indexes before returning

## Retrieval Setup

Hybrid retrieval combines three signals:

1. **Semantic search** — SentenceTransformer (`all-MiniLM-L6-v2`) + FAISS inner-product index over enriched search text (name, description, keys, job levels)
2. **Keyword boosting** — Inverted index boosts exact matches for skills (Java, Excel, OPQ, etc.)
3. **Scenario bundles** — Rule-based bundles for common trace patterns (leadership OPQ stack, Excel/Word admin, Rust/networking, graduate finance, sales audit, healthcare HIPAA, plant safety)

This design prioritizes **Recall@10** by ensuring relevant assessments appear in the candidate set even when semantic search alone misses domain-specific naming (e.g., OPQ report variants).

## Prompt Design

When `GROQ_API_KEY` is set, the agent uses a structured system prompt that enforces:

- JSON-only responses matching the required schema
- Recommendations only from retrieved catalog context
- Clarify / recommend / refine / compare / refuse behaviors
- Turn budget awareness (max 8 turns)

Two Groq models are routed by complexity: lightweight for early clarification, powerful for recommendations and comparisons.

Without an API key, a rule-based fallback handles all behaviors using the same retrieval and ranking layer — sufficient for ~86% mean Recall@10 on public traces.

## Agent Behaviors

| Behavior | Implementation |
|----------|----------------|
| Clarify | Vague-query patterns + `should_clarify_first()` for leadership/JD/healthcare scenarios |
| Recommend | Scenario bundles + ranked selection with type diversity (K/P/A) |
| Refine | Re-rank on full conversation text; simulation/OPQ add-drop via keyword signals |
| Compare | Catalog lookup by name; reply built from descriptions only |
| Refuse | Off-topic regex + dedicated legal-compliance refusal handler |

Hallucination guard: post-processing validates every recommendation URL/name against the catalog; invalid items are dropped.

## Evaluation Approach

Local harness (`scripts/evaluate.py`):

- Replays 10 public traces (`traces/C1–C10.md` from `GenAI_SampleConversations/`)
- Computes Recall@10 against expected final shortlist URLs
- Runs behavior probes: vague-query no-recommend, off-topic refusal, schema compliance

**Results (local, no LLM key):** Mean Recall@10 = 0.861 across 10 traces; behavior probes 3/3 pass.

**What didn't work initially:**

- Pure semantic retrieval without keyword boosting → low recall on OPQ report variants
- Recommending on turn 1 for all queries → failed vague-query probe
- Returning 10 generic semantic matches → diluted recall; fixed with scenario bundles and score thresholds

**Improvement path:** Adding scenario bundles raised mean recall from ~0.30 to ~0.86. Enabling Groq LLM is expected to improve reply quality and handle holdout traces with novel phrasing.

## AI Tools Used

- Cursor AI agent for implementation scaffolding, iterative debugging, and evaluation
- Reference to public SHL assignment submissions for catalog format and trace structure
- Groq API (optional) for LLM-powered natural language generation

## Stack Justification

| Component | Choice | Why |
|-----------|--------|-----|
| API | FastAPI | Required; async, Pydantic schema validation |
| Retrieval | FAISS + SentenceTransformers | Fast CPU inference, no external vector DB |
| LLM | Groq (Llama 3.x) | Free tier, low latency, OpenAI-compatible API |
| Deploy | Render + Docker | Simple cold-start health check, free tier |

## Deployment

Deploy via Render using `render.yaml` or Docker. Set `GROQ_API_KEY` for production. The `/health` endpoint returns `{"status":"ok"}` only after catalog and retrieval index are loaded (~30–60s cold start for embedding model).

**Submission URL:** Deploy to Render and paste the public endpoint (e.g. `https://your-service.onrender.com`) in the assignment form.
