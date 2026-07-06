# CityPulse — Animated Decision Intelligence Platform

Single-page, zero-build frontend (HTML/CSS/JS + Chart.js) + FastAPI backend. Every question you ask updates the KPI counters, all 4 charts, and the anomaly/recommendation feeds together — no separate tabs.

## Design
Dark glassmorphic UI, cyan→violet gradient accents, "Space Grotesk" headers + "Inter" body + "JetBrains Mono" data. Signature element: a **pulse-grid canvas background** — a sensor-grid of dots that sends an expanding ping (like a city sensor network) every few seconds and whenever you ask a question, lighting up nodes along the wavefront. Includes dark/light toggle, animated counters, staggered card entrances, typing-dots "AI thinking" sequence, and Chart.js animated bar/donut/line charts.

## Run it (2 steps)
```bash
pip install -r backend/requirements.txt
cd backend && uvicorn app:app --reload --port 8080
```
Open **http://localhost:8080** — frontend is served directly by the backend (no separate frontend server/build needed).

Optional: add `GEMINI_API_KEY` to `.env` for full LLM answers (falls back to an offline heuristic otherwise).

## How dynamic updates work
`ask()` in `index.html` calls `POST /query` with your question + selected ward/category filters. The backend (`agents.py Orchestrator`) filters the dataset, recomputes stats/anomalies/forecast, and returns everything in one payload — the frontend then redraws KPIs, all 4 charts, and the alert/recommendation feeds from that single response.

## Deploy
```bash
docker build -t citypulse -f deployment/Dockerfile .
gcloud run deploy citypulse --image gcr.io/PROJECT/citypulse --region us-central1 --allow-unauthenticated
```

## Structure
```
citypulse/
├── backend/ (app.py, agents.py, data_processor.py, ml_predictor.py, rag_engine.py)
├── frontend/index.html   (single animated file, no build step)
├── data/sample_data.csv  (1200 synthetic civic complaints)
└── deployment/Dockerfile
```

## Not included (flagged as future work, not faked)
Voice input, 3D globe, WebSocket collaboration, PDF export — cut to keep everything shipped actually functional rather than decorative stubs. Say the word and I'll add any of these next.
