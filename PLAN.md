# Project Implementation Plan

**Title:** Building Damage Severity Prediction and Survivor Detection After Disasters Using Drone Imagery and Deep Learning

## Overview

This repository implements an end-to-end disaster response AI platform composed of three FastAPI microservices (`damage-service`, `survivor-service`, `gateway`), a React + Leaflet web dashboard (`frontend`), and an offline ML pipeline (`ml/`, `notebooks/`) for dataset acquisition, preparation, training, and evaluation.

**Global Engineering Constraints:**
- Fixed random seed `42` everywhere.
- No fabricated metrics, coordinates, or placeholder predictions. `MOCK_MODE=false` by default.
- Per-service virtual environments (`.venv`) on Windows (`Python 3.13.2` locally; `python:3.11-slim` in Dockerfiles).
- Pip and ML download caches kept on `D:\final_year_dl_project` due to low free space on `C:` (`12.47 GB` free vs `206.57 GB` on `D:`).
- **No CUDA GPU on this machine:** Follow the No-GPU rule in Phases 4–6 (run <= 50-sample 1-epoch CPU smoke tests to produce `SMOKE-TEST WEIGHTS, NOT ACCURATE`, generate `notebooks/colab_train_*.ipynb` for T4 GPU training, and report full training as `NOT TESTED` until run on Colab/GPU).

---

## Phases, Tasks, Expected Outputs, and Risks

### Phase 0: Preflight
- **Tasks:** Inspect OS, Python, pip, git, Docker, Node/npm, GPU (`nvidia-smi`, `torch.cuda`), RAM, disk space, internet, and Kaggle credentials. Initialize git with `.gitignore` (R5). Write `PLAN.md` and `reports/preflight.md`.
- **Expected Outputs:** `PLAN.md`, `reports/preflight.md`, `.gitignore`, initial git commit.
- **Risks:** Missing Kaggle credentials (blocks Phase 2 Kaggle downloads); no GPU (triggers No-GPU rule in Phases 4–6); low `C:` free space (mitigated by directing caches to `D:`).

### Phase 1: Scaffold
- **Tasks:** Create repository layout (`shared/`, `services/{gateway,damage_service,survivor_service}`, `frontend/`, `ml/`, `notebooks/`, `data/`, `models/`, `reports/`, `logs/`, `scripts/`, `docs/`). Create `.env.example`, `ruff.toml`, `docs/ASSUMPTIONS.md`, `README.md`, `shared/` Pydantic contract package, per-service `requirements.txt`, skeleton apps/tests, and per-service virtual environments.
- **Expected Outputs:** Clean `ruff check .`, passing `pytest` collection across all services, Phase 1 commit.
- **Risks:** Dependency compatibility on Python 3.13.2 (mitigated by testing installs in service `.venv`s immediately and documenting any pinned adjustments in `docs/ASSUMPTIONS.md`).

### Phase 2: Download Data
- **Tasks:** Implement `ml/data/common.py` (disk check requiring >= 2.5x archive size, resumable HTTP/Kaggle downloads, SHA-256 verification, `data/MANIFEST.json`), `download_xbd.py`, `download_visdrone.py`, `download_sard.py`. Run VisDrone download immediately; run Kaggle downloads (`xBD`, `SARD`) once Kaggle credentials are configured. Validate image/label counts and corrupt files into `reports/data_checks/`.
- **Expected Outputs:** Raw datasets in `data/raw/`, `data/MANIFEST.json`, `reports/data_checks/download_summary.md`.
- **Risks:** Missing/expired Kaggle credentials; archive layout variations (`xview2` vs `xbd` directory layouts); VisDrone URL timeouts (mitigated with fallback GitHub mirrors and resumable downloads).

### Phase 3: Prepare Data
- **Tasks:**
  - `3a`: Parse xBD post-disaster JSONs (`features.xy`, Shapely WKT polygons, `subtype`), crop with 15% context padding (drop `< 16 px` short side), fixed label order `["no_damage", "minor_damage", "major_damage", "destroyed"]` saved to `models/damage_classifier/class_names.json`, image-level/event-grouped non-leaking splits + untouched official xBD test set, write metadata CSV.
  - `3b`: Build xBD YOLO building-detection dataset (`building` single class, 1024x1024 normalized boxes, same image-level splits, `data.yaml`).
  - `3c`: Convert VisDrone to YOLO `person` dataset (merge `pedestrian` + `people`, drop others/ignored).
  - `3d`: Convert SARD to YOLO `person` dataset (inspect class names, remap all human classes to `person`).
  - `3e`: Render 20 random labeled overlays per dataset into `reports/data_checks/` for visual inspection.
- **Expected Outputs:** Processed datasets in `data/processed/`, `models/damage_classifier/class_names.json`, `reports/data_checks/prep_summary.md` and overlay images.
- **Risks:** Polygon coordinate formatting (`xy` vs `lng_lat`) in xBD JSONs; SARD class ID mismatches (mitigated by inspecting raw label files before converting).

### Phase 4: Train Building Detector (damage-service Stage A)
- **Tasks:** Implement YAML-driven `ml/training/train_building_detector.py` (YOLOv8s from COCO weights, `imgsz: 1024`, single class `building`, early stopping, AMP, seed 42). Under No-GPU rule: run 1-epoch CPU smoke test on <= 50 samples, save smoke-test `models/building_detector/best.pt` + metrics JSON + PR curve + 10 prediction samples, and generate Colab notebook.
- **Expected Outputs:** `ml/training/train_building_detector.py`, `ml/training/configs/building_detector.yaml`, `models/building_detector/best.pt` (smoke-test labeled), `reports/building_detector/`, `notebooks/colab_train_building_detector.ipynb`.
- **Risks:** Slow CPU inference at 1024px (mitigated by <= 50-sample smoke test locally and Colab T4 for full training).

### Phase 5: Train Damage Classifier (damage-service Stage B)
- **Tasks:** Implement `ml/training/train_damage_classifier.py` (ResNet50 ImageNet weights, 224x224, two-phase fine-tuning head+layer4 then layer3, augmentations, class-weighted CE + label smoothing 0.05, AdamW, cosine LR, gradient clipping, checkpoint selection by validation macro-F1). Evaluate on test split (accuracy, macro-F1, per-class P/R/F1, confusion matrix PNG + JSON). Under No-GPU rule: run 1-epoch CPU smoke test on <= 50 samples, generate Colab notebook, mark full training `NOT TESTED`.
- **Expected Outputs:** `ml/training/train_damage_classifier.py`, `ml/training/configs/damage_classifier.yaml`, `models/damage_classifier/best.pt` (smoke-test labeled), `models/damage_classifier/class_names.json`, `reports/damage_classifier/`, `notebooks/colab_train_damage_classifier.ipynb`.
- **Risks:** Extreme class imbalance (`no_damage` vs `major_damage`/`destroyed`); mitigated by class weights and macro-F1 checkpointing.

### Phase 6: Train Survivor Detector (survivor-service)
- **Tasks:** Implement `ml/training/train_survivor_detector.py` (Stage 1: YOLOv8s on VisDrone `person` at `imgsz` 960/1280; Stage 2: fine-tune on SARD with lower LR). Implement threshold tuning on validation PR curve (max recall s.t. precision >= 0.5) saved to `models/survivor_detector/config.json`. Implement optional `TILED_INFERENCE` comparison. Under No-GPU rule: run 1-epoch CPU smoke test on <= 50 samples, generate Colab notebook, mark full training `NOT TESTED`.
- **Expected Outputs:** `ml/training/train_survivor_detector.py`, `ml/training/configs/survivor_detector.yaml`, `models/survivor_detector/best.pt`, `models/survivor_detector/config.json`, `reports/survivor_detector/`, `notebooks/colab_train_survivor.ipynb`.
- **Risks:** Tiny person scale in aerial images (addressed via 960/1280 imgsz and optional SAHI-style tiled inference).

### Phase 7: Build `damage-service` (:8001)
- **Tasks:** Implement FastAPI app loading YOLOv8 building detector + ResNet50 classifier at startup. Implement `POST /predict` (JPEG/PNG validation <= 25 MB, <= 8000 px, conf >= 0.25, NMS, 15% crop padding, batch classification, 0-building valid response), `GET /health`, `GET /version`, `MOCK_MODE` guard, and pytest suite including class-order verification against `class_names.json`.
- **Expected Outputs:** `services/damage_service/`, passing pytest suite, live `/health` verification.
- **Risks:** Memory footprint of two models in one service (mitigated by single shared inference batch and `torch.no_grad()`).

### Phase 8: Build `survivor-service` (:8002)
- **Tasks:** Implement FastAPI app loading YOLOv8 survivor detector + `config.json` threshold (`TILED_INFERENCE` configurable). Implement `POST /detect`, `GET /health`, `GET /version`, `MOCK_MODE` guard, and pytest suite.
- **Expected Outputs:** `services/survivor_service/`, passing pytest suite, live `/health` verification.
- **Risks:** Slow tiled inference on large CPU images (make `TILED_INFERENCE` configurable via env var and test latency).

### Phase 9: Build `gateway` (:8000)
- **Tasks:** Implement FastAPI app with SQLAlchemy 2.x + SQLite persistence, EXIF DMS-to-decimal GPS parser (`exif`/`manual`/`none`), concurrent `httpx` calls to `:8001` and `:8002` (30s timeout, 2 retries, graceful partial-failure handling), deterministic priority score (`0-10`, `LOW`/`MEDIUM`/`HIGH`/`CRITICAL`), annotated image rendering (OpenCV/Pillow), endpoints (`POST /api/analyze`, `GET /api/results`, `GET /api/results/{id}`, `GET /api/results/{id}/annotated`, `GET /api/health`), request IDs, structured logs, CORS, and comprehensive tests.
- **Expected Outputs:** `services/gateway/`, passing contract/EXIF/priority/partial-failure tests with live downstream services.
- **Risks:** EXIF orientation / missing GPS IFD edge cases (handle safely with fallback to `"manual"` or `"none"`).

### Phase 10: Build `frontend` (:5173 dev / :8080 docker)
- **Tasks:** Scaffold React 18 + Vite + `react-leaflet` + `axios` app. Implement map view with damage-colored markers + purple survivor badge, sortable ranked priority list, detail panel with annotated image + counts + confidences + GPS source, drag-and-drop upload with map-click pin fallback, "No location" list, 3-service health status indicator, visible `MOCK_MODE` banner, loading/error/empty states.
- **Expected Outputs:** `frontend/`, clean `npm run build`, manual browser verification (via browser subagent or documented run).
- **Risks:** Leaflet marker icon bundling in Vite (explicitly configure Leaflet icon assets or custom SVG/divIcons).

### Phase 11: Packaging
- **Tasks:** Create `Dockerfile` per service (`python:3.11-slim`, CPU torch wheels), `frontend/Dockerfile` (nginx), `docker-compose.yml` (healthchecks, `depends_on`, volumes for `models/` and `data/`), plus `scripts/run_all.ps1` and `scripts/run_all.sh`. Test `scripts/run_all.ps1` since Docker is absent on this host.
- **Expected Outputs:** Docker configs + working `scripts/run_all.ps1` and `scripts/run_all.sh`.
- **Risks:** Docker unverified locally because `docker` is not installed (mark `docker compose up` as `NOT TESTED` with reason, verify `scripts/run_all.ps1` as `PASSED`).

### Phase 12: End-to-End Test and Evaluation
- **Tasks:** Create `scripts/e2e_demo.py` (uploads >= 10 images across xBD test + VisDrone/SARD val, validates JSON contract, saves annotated images to `reports/samples/`), evaluation script generating `reports/FINAL_EVALUATION.md` with real metrics, median/p95 latencies, and qualitative drone domain-gap notes.
- **Expected Outputs:** `scripts/e2e_demo.py`, `ml/evaluation/`, `reports/samples/`, `reports/FINAL_EVALUATION.md`.
- **Risks:** Smoke-test weights will have low accuracy; report honestly and label clearly.

### Phase 13: Documentation
- **Tasks:** Write `README.md`, `SETUP.md`, `docs/ARCHITECTURE.md` (Mermaid), `docs/API.md`, `docs/DATASETS.md` (CC BY-NC-SA 4.0 and citations), `docs/MODEL_CARDS/` (all 3 models), `LIMITATIONS_AND_REQUIREMENTS.md`, `docs/VIVA_NOTES.md`.
- **Expected Outputs:** Complete documentation suite matching actual verified repo state.
- **Risks:** Doc drift from actual endpoints/filenames (mitigated by writing docs after code verification).
