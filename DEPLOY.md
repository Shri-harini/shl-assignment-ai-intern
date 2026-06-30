# Deployment Guide

This project is ready to deploy. You need a public URL for SHL submission.

## Option A: Render (recommended)

1. Push the repository to GitHub
2. Sign in at [render.com](https://render.com)
3. New → Blueprint → connect repo (uses `render.yaml`)
4. Add secret: `GROQ_API_KEY` (free key from [console.groq.com](https://console.groq.com))
5. Deploy and wait for build (~5–10 min first time)
6. Test:
   - `GET https://YOUR-SERVICE.onrender.com/health` → `{"status":"ok"}`
   - `POST https://YOUR-SERVICE.onrender.com/chat` with sample JSON

**Cold start:** First `/health` may take up to 2 minutes while embeddings load.

## Option B: Docker on any host

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key shl-recommender
curl http://localhost:8000/health
```

## Option C: Hugging Face Spaces

1. Create a new Docker Space
2. Upload repo files
3. Set `GROQ_API_KEY` in Space secrets
4. Expose port 8000

## Pre-deploy checklist

- [ ] `data/catalog.json` present (run `python scripts/scrape_catalog.py`)
- [ ] `GROQ_API_KEY` set in environment (optional but improves reply quality)
- [ ] `/health` returns 200 with `{"status":"ok"}`
- [ ] `/chat` responds within 30 seconds
- [ ] Submit public URL + `APPROACH.md` in assignment form

## Local verification before deploy

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
python scripts/evaluate.py --api-base http://127.0.0.1:8000
```

Expected: Mean Recall@10 ≥ 0.85, behavior probes 3/3 pass.
