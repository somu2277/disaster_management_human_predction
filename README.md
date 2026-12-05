# Disaster Response AI: Building Damage Severity & Survivor Detection

Final year engineering project implementing post-disaster aerial/drone imagery analysis using deep learning and a decoupled microservices architecture.

## Services & Components

- `services/gateway` (`:8000`): FastAPI orchestrator, EXIF GPS extraction, concurrent inference calls, deterministic priority scoring, SQLite persistence, annotated image rendering, and optional Groq Situation Briefing (`GET /api/results/{id}/briefing`).
- `services/damage_service` (`:8001`): YOLOv8 building detector + ResNet50 4-class damage severity classifier (`no_damage`, `minor_damage`, `major_damage`, `destroyed`).
- `services/survivor_service` (`:8002`): YOLOv8 aerial person/survivor detector (two-stage VisDrone + SARD fine-tuning, optional SAHI-style tiled inference).
- `frontend` (`:5173` dev / `:8080` docker): React + Vite + Leaflet dashboard.
- `ml/`: Dataset downloaders, preprocessing, YAML-driven training, and evaluation scripts.
- `notebooks/`: Google Colab T4 GPU training notebooks.
- `shared/`: Single-source-of-truth Pydantic v2 contracts.

## Optional Feature: Situation Briefing (Groq LLM + Template Fallback)

- **Off by default (`BRIEFING_ENABLED=false`)**: The entire pipeline runs offline without any Groq API key or internet connection. When disabled or unavailable, the system generates a deterministic template briefing locally.
- **Model configuration (`GROQ_MODEL`)**: No model ID is hardcoded in source code. After querying Groq's live `GET /openai/v1/models` endpoint (`allam-2-7b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, plus guard/audio models), the verified English text model chosen for `.env` is `openai/gpt-oss-20b`.
- **Privacy & data boundary**: Only non-image structured counts (building counts per class, survivor count, priority score/level, timestamp, warning, and optional 3-decimal rounded coordinates ONLY if explicitly enabled) leave the machine. Images, filenames, and file paths are never sent.
- **Reliability**: Generated text is validated programmatically for numbers and sentence count (`<= 4`), falling back to the deterministic template on any error, timeout, rate limit, or validation failure.

See [PLAN.md](PLAN.md), [SETUP.md](SETUP.md), [LIMITATIONS_AND_REQUIREMENTS.md](LIMITATIONS_AND_REQUIREMENTS.md), and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
