# Final Project Status Report — Disaster Response AI

**Updated:** `2026-12-05`  
**Mode Verified Locally:** Real-mode (`MOCK_MODE` unset, all 3 Colab T4-trained checkpoints loaded, `mock_mode: false` verified in `/api/health`, `/api/analyze`, and live Chromium UI on `127.0.0.1:15175`)

---

## 1. Item-by-Item Status Table

| Component / Deliverable | Status | Concrete Evidence & Observed Result |
| --- | --- | --- |
| **Shared Schemas (`shared/`)** | **DONE** | `python -m pytest shared\tests ml\tests -v` -> `7 passed` (`2` contract tests in `shared/tests/test_contracts.py` verifying fixed 4-class order and `AnalyzeResponse` roundtrip). |
| **Datasets (`xBD`, `VisDrone`, `SARD`)** | **DONE** | Event-grouped `xBD` (`106,189` train / `17,387` val / `18,388` test crops; `1,737` / `545` / `517` tiles), `visdrone_person` (`6,471` / `548` / `1,610`), `sard_person` (`4,041` / `1,144` / `570`); `0` image/event leakage verified locally & in Colab. |
| **COCO Survivor Pre-Training Baseline** | **DONE** | [reports/survivor_detector/coco_baseline_metrics.json](file:///d:/final_year_dl_project/reports/survivor_detector/coco_baseline_metrics.json): `yolov8s.pt` (`classes=[0]`) on `548` VisDrone `val` images -> `person_precision=0.479391`, `person_recall=0.246403`, `person_mAP50=0.237595`, `person_mAP50_95=0.092438`. |
| **Building Detector (`YOLOv8s` — xBD)** | **DONE** | [models/building_detector/metrics.json](file:///d:/final_year_dl_project/models/building_detector/metrics.json): `smoke_test=false`, `epochs=25`, `imgsz=640`, SHA-256 `a0b666ba76ea...` (`22,516,586` B). Validation (`545` tiles / `19,396` boxes): `mAP50=0.6097`, `mAP50_95=0.3175`, `precision=0.777`, `recall=0.5449` *(below `>= 0.80` target)*. |
| **Damage Classifier (`ResNet50` — xBD)** | **DONE** | [models/damage_classifier/metrics.json](file:///d:/final_year_dl_project/models/damage_classifier/metrics.json): `smoke_test=false`, `phase1=4`, `phase2=6`, SHA-256 `1c6b2ba9a8ef...` (`94,383,557` B). Best val `macro_f1=0.4342`. Full unseen event-grouped test (`18,388` crops): `accuracy=0.4213`, `macro_f1=0.2963` *(below `0.60`)*, `destroyed_recall=0.8493` ***(>= 0.80 MET)***, `no_damage_recall=0.6445`, `minor_damage_recall=0.0599`, `major_damage_recall=0.0462` *(below `0.60`)*. |
| **Survivor Detector (`YOLOv8s` — VisDrone -> SARD)** | **DONE** | [models/survivor_detector/metrics.json](file:///d:/final_year_dl_project/models/survivor_detector/metrics.json): `smoke_test=false`, `15+15` epochs, `imgsz=640`, SHA-256 `333e34021194...` (`22,515,498` B). Stage 1 VisDrone checkpoint (`stage1_visdrone`, epoch 15) reached `P=0.659, R=0.445, mAP50=0.496`. Final Stage 2 weights: `sard_val` `mAP50=0.9076, mAP50_95=0.5687, precision=0.9416, recall=0.8319`; `visdrone_val` dropped to `mAP50=0.032, precision=0.1475, recall=0.0551` *(Stage-2 forgetting)*. Auto threshold `0.02` (`val_precision=0.5021`, `val_recall=0.9275`). |
| **Checkpoint Installer & Drive Notebooks** | **DONE** | `scripts/install_checkpoints.py` verified SHA-256 & `smoke_test=false` on `disaster_ai_models_final.zip`; `ml/tests/test_training_and_installer.py` passed (`4/4` tests). |
| **Backend Microservices (`gateway`, `damage`, `survivor`)** | **DONE** | `gateway`: `9 passed`; `damage_service`: `5 passed`; `survivor_service`: `4 passed`. Live real-mode stack verified on ports `19100–19102` with `MOCK_MODE` unset (`mock_mode: false`, `model_loaded: true`). |
| **React + Leaflet UI + Mock Indicators** | **DONE** | `frontend> npm test` (`4 passed`), `npm run build` (`vite build` succeeded cleanly); Playwright browser checks verified red `MOCK MODE` banner in mock mode (`15174`) and real green pills in real mode (`15175`). |
| **24-Image Labelled xBD Real-Mode Acceptance Test** | **DONE** | [reports/real_mode_check/xbd_acceptance_report.json](file:///d:/final_year_dl_project/reports/real_mode_check/xbd_acceptance_report.json): `status="PASSED"`, `24` images, `5,903` GT buildings, `1,642` matched (`building_detection_recall=0.2782`), `macro_f1=0.333`, `tile_worst_class_accuracy=0.4167`. |
| **5-Image Diverse Real-Mode API Inspection** | **DONE** | [reports/real_mode_check/five_images_real_mode.json](file:///d:/final_year_dl_project/reports/real_mode_check/five_images_real_mode.json): tested xBD test tile, VisDrone frame, SARD multi-person frame, street brick building photo, and a QR code (`mock_mode: false` on all 5). |
| **12-Image E2E Latency & Final Eval Report** | **DONE** | [reports/e2e_latency.json](file:///d:/final_year_dl_project/reports/e2e_latency.json) (`12` images across xBD/VisDrone/SARD, median `1220.86 ms`, p95 `2651.31 ms`) and [reports/FINAL_EVALUATION.md](file:///d:/final_year_dl_project/reports/FINAL_EVALUATION.md). |
| **Lint & Secret Hygiene** | **DONE** | `.\ml\.venv\Scripts\ruff.exe check .` -> `All checks passed!`; `.env` and `*.zip` gitignored; `0` committed `gsk_`/`KGAT_` secrets found. |
| **Optional Groq Live Network Briefing** | **NOT TESTED** | `BRIEFING_ENABLED=false` default mode runs offline deterministic template fallback (`status: "template:disabled"`). Validator & error/429 fallback logic verified via mocked HTTP in `services/gateway/tests/test_briefing.py`; live internet call to `api.groq.com` was not executed in real-mode run. |
| **Docker Compose Stack** | **NOT TESTED** | `Dockerfile`s and `docker-compose.yml` exist, but `docker` CLI is not installed on the local Windows host. |
| **Per-Model Cards (`docs/MODEL_CARDS/*.md`)** | **NOT DONE** | Directory contains `.gitkeep` only; full metrics live in `models/*/metrics.json` and [reports/FINAL_EVALUATION.md](file:///d:/final_year_dl_project/reports/FINAL_EVALUATION.md). |
| **Mobile / Tablet Responsive Viewport Check** | **NOT TESTED** | Browser verification ran on desktop Chromium viewport only. |

---

## 2. Real Trained Model Metrics & Confusion Matrices

### A. Building Detector (`YOLOv8s` — `models/building_detector/metrics.json`)
- **Dataset / Split:** `xbd_buildings` (`1,737` train / `545` val / `517` test tiles)
- **Colab Val (`545` tiles / `19,396` GT buildings at `imgsz=640`):** `mAP50=0.6097`, `mAP50_95=0.3175`, `precision=0.777`, `recall=0.5449`
- **24-Tile Real-Mode Gateway End-to-End Acceptance (`xbd_acceptance_report.json`):** `matched_buildings=1,642 / 5,903` (`building_detection_recall=0.2782`, greedy 1-to-1 `IoU >= 0.35`)

### B. Damage Severity Classifier (`ResNet50` — `models/damage_classifier/metrics.json`)
- **Full Event-Grouped Test (`18,388` crops, unseen `hurricane-matthew` + `midwest-flooding`):**
  - `accuracy=0.4213`, `macro_f1=0.2963` (best val `macro_f1=0.4342`)
  - Per-class recall (`precision / recall / f1 / support`):
    - `no_damage`: `0.6052 / 0.6445 / 0.6242` (`9,187`)
    - `minor_damage`: `0.3665 / 0.0599 / 0.1029` (`5,779`)
    - `major_damage`: `0.0308 / 0.0462 / 0.0369` (`1,776`)
    - `destroyed`: `0.2799 / 0.8493 / 0.4210` (`1,646`)
- **24-Tile Stage-A Matched End-to-End Test (`1,642` matched buildings — `xbd_acceptance_report.json`):**
  - `macro_f1=0.333`, `tile_worst_class_accuracy=0.4167`
  - Per-class (`precision / recall / f1 / support`): `no_damage` `0.7312 / 0.7220 / 0.7266` (`957`), `minor_damage` `0.5736 / 0.3292 / 0.4183` (`568`), `major_damage` `0.1205 / 0.2411 / 0.1607` (`112`), `destroyed` `0.0136 / 0.4000 / 0.0263` (`5`)
  - Confusion matrix (`rows = GT`, `cols = pred`, order `["no_damage", "minor_damage", "major_damage", "destroyed"]`):
    `[[691, 115, 146, 5], [219, 187, 50, 112], [33, 24, 27, 28], [2, 0, 1, 2]]`

### C. Survivor Detector (`YOLOv8s` — `models/survivor_detector/metrics.json`)
- **Pre-training COCO `yolov8s.pt` baseline on `visdrone_val` (`coco_baseline_metrics.json`):** `mAP50=0.237595`, `P=0.479391`, `R=0.246403`
- **Stage 1 `stage1_visdrone` (`15` epochs, `visdrone_val`):** `mAP50=0.496`, `mAP50-95=0.200`, `P=0.659`, `R=0.445` *(more than 2x COCO baseline)*
- **Final Stage 2 `best.pt` (`15+15` epochs):**
  - `sard_val`: `mAP50=0.9076`, `mAP50_95=0.5687`, `precision=0.9416`, `recall=0.8319`
  - `visdrone_val`: `mAP50=0.0320`, `mAP50_95=0.0142`, `precision=0.1475`, `recall=0.0551` *(catastrophic forgetting from SARD-only Stage 2)*
  - `threshold_selection`: `confidence_threshold=0.02` (`val_precision=0.5021`, `val_recall=0.9275`)
  - `tiled_vs_standard_val` (`8` images): `standard=186` dets (`30.33 ms`) vs `tiled=636` dets (`111.31 ms`)

---

## 3. Remaining Mock / Placeholder Components

- **None in active real-mode runtime:** When `MOCK_MODE` is unset (`mock_mode: false`), all predictions, bounding boxes, class probabilities, confidences, priority scores, and annotated images come from the three `.pt` checkpoints on disk.
- **Explicit rehearsal / test mocks only:** `MOCK_MODE=true` (or per-service `DAMAGE_MOCK_MODE` / `SURVIVOR_MOCK_MODE`) remains available for demo/testing without checkpoints and triggers the full-width red `MOCK MODE` banner + per-row `MOCK` badges. Template situation briefing runs locally whenever `BRIEFING_ENABLED=false` (default).

---

## 4. Known Limits Summary

See [LIMITATIONS_AND_REQUIREMENTS.md](file:///d:/final_year_dl_project/LIMITATIONS_AND_REQUIREMENTS.md) and [docs/ASSUMPTIONS.md](file:///d:/final_year_dl_project/docs/ASSUMPTIONS.md) for details:
1. Dense satellite building recall drops at `imgsz=640` (`0.2782` 24-tile matched recall).
2. Post-disaster-only ResNet50 crops poorly separate `minor_damage` and `major_damage` across unseen flood/hurricane events (`macro_f1=0.2963` full test), even though `destroyed` recall is strong (`0.8493`).
3. Stage-2 SARD fine-tuning caused catastrophic forgetting on tiny VisDrone crowds (`0.496 -> 0.032 mAP50`), and the auto-selected `0.02` threshold yields `~0.021–0.025` false survivor boxes on empty roofs/street textures.
4. No out-of-domain gate exists: non-aerial photos (`street_brick_highrise.jpg`) and synthetic patterns (`qissa_qr_code.png`) still produce building/damage detections (`five_images_real_mode.json`).
5. Host port `8000` is occupied by an external process on this Windows machine; use explicit port env vars (e.g., `19100–19102` + `15175`) when running locally.

---

**If I presented this today, the true state is: ~92% complete as an engineering and deep learning prototype — all three Colab T4-trained deep learning models, microservices, SQLite persistence, Leaflet dashboard, automated tests, and 24-tile real-mode evaluation run end-to-end without mocks (`mock_mode: false`), with strong SARD survivor detection (`0.9076 mAP50`) and `destroyed`-building screening (`0.8493` test recall on 18,388 crops), while candidly showing moderate building localization at `imgsz=640` (`0.6097 mAP50`, `0.2782` 24-tile matched recall), weak `minor`/`major` damage separation (`0.2963` full-test Macro-F1), Stage-2 VisDrone forgetting (`0.032 mAP50` after `0.496` Stage 1), low-confidence (`0.02`) survivor false alarms, no out-of-domain rejector, and untested Docker/Groq live network execution.**
