# Disaster Response AI: Building Damage Severity & Survivor Detection

Final year engineering project implementing post-disaster aerial/drone imagery analysis using deep learning and a decoupled microservices architecture.

## Services & Components

- `services/gateway` (`:8000`): FastAPI orchestrator, EXIF GPS extraction, concurrent inference calls, deterministic priority scoring, SQLite persistence, annotated image rendering.
- `services/damage_service` (`:8001`): YOLOv8 building detector + ResNet50 4-class damage severity classifier (`no_damage`, `minor_damage`, `major_damage`, `destroyed`).
- `services/survivor_service` (`:8002`): YOLOv8 aerial person/survivor detector (two-stage VisDrone + SARD fine-tuning, optional SAHI-style tiled inference).
- `frontend` (`:5173` dev / `:8080` docker): React + Vite + Leaflet dashboard.
- `ml/`: Dataset downloaders, preprocessing, YAML-driven training, and evaluation scripts.
- `notebooks/`: Google Colab T4 GPU training notebooks.
- `shared/`: Single-source-of-truth Pydantic v2 contracts.

See [PLAN.md](PLAN.md) for the phase-by-phase build plan and [SETUP.md](SETUP.md) for setup instructions (completed in Phase 13).
