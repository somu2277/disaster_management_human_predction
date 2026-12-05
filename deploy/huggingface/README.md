---
title: Disaster Response AI Backend
emoji: 🛰️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
---

# Disaster Response AI — Combined Backend Space

Runs `damage-service` (`:8001` internal), `survivor-service` (`:8002` internal), and `gateway` (`0.0.0.0:7860` public) inside a single 16 GB CPU Docker Space.

## Endpoints
- `GET /` — readiness JSON
- `GET /api/health` — model and downstream service health
- `POST /api/analyze` — building damage + survivor triage inference
- `GET /api/results` — paginated stored incidents

## Recommended Space Variables / Secrets
- `CORS_ORIGINS`: comma-separated frontend origins (e.g. `https://your-app.vercel.app`)
- `CORS_ORIGIN_REGEX`: regex for hosted previews (defaults to `^https://.*\.vercel\.app$`)
- `BRIEFING_ENABLED`: `false` (default template fallback) or `true`
- `GROQ_API_KEY` *(Secret)* & `GROQ_MODEL`: optional Groq summarization settings
