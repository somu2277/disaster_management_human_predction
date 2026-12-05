# Phase A Diagnosis Report (`DIAGNOSIS.md`)

**Date:** 2026-12-04  
**Scope:** Root-cause investigation of constant predictions (`1 building`, `major_damage`, `88.0% / 65.0%`, `1 survivor`, `81.0%`, score `6/HIGH`, `69 ms` latency), missing mock-mode banner visibility, unreadable annotation labels, duplicate queue rows, and unflagged out-of-domain street photo.  
**Rule followed:** Read-only diagnosis only — **zero source code modified**.

---

## 1. Evidence Collected (Phase A Steps 1–6)

### A1. Code Search (`mock|random|placeholder|hardcod|TODO|FIXME|0\.88|0\.65|0\.81`)
- `services/damage_service/app/config.py:15` — `mock_mode: bool = False`
- `services/damage_service/app/inference.py:80,107-125,190-214` — `if self.mock_mode:` returns hardcoded `detector_confidence=0.88`, `damage_class="major_damage"`, `"major_damage": 0.65`, fixed box `[0.2w, 0.2h, 0.6w, 0.6h]`, `mock_mode=True`
- `services/survivor_service/app/config.py:15` — `mock_mode: bool = False`
- `services/survivor_service/app/inference.py:107,131-140,178-195` — `if self.mock_mode:` returns hardcoded `confidence=0.81`, fixed box `[0.4w, 0.4h, 0.46w, 0.52h]`, `mock_mode=True`
- `services/gateway/app/config.py:15` — `mock_mode: bool = False`
- `services/gateway/app/main.py:138,152,156,213,225,240,269` — aggregates `mock_mode` from downstream services
- `frontend/src/App.jsx:293-296,345-350` — renders `.mock-banner` when `anyMockMode` is true; `#412,#425` HTML input `placeholder`
- `frontend/src/styles.css:117` — `.mock-banner` uses static positioning (`#854d0e` brown/amber, not sticky, not red)
- `ml/training/common.py:22-24,49`, `ml/training/train_damage_classifier.py:68,200-202`, `ml/data/visualize_samples.py:38,88` — deterministic seed `42` & torchvision data augmentation only
- Test fixtures only: `services/damage_service/tests/test_damage_service.py:76,89`, `services/survivor_service/tests/test_survivor_service.py:57`, `services/gateway/tests/test_gateway.py:152`
- **Zero `TODO` or `FIXME` hits anywhere.**

### A2. Environment & Config Check
- `.env` exists in repo root: `False` (`MOCK_MODE` defaults to `False` in `.env.example` and all three `services/*/app/config.py` files).
- **Silent fallback check:** Does any code path fall back to mock when a checkpoint is missing? **NO.** In `services/damage_service/app/inference.py:135` and `services/survivor_service/app/inference.py:144`, `load()` raises `RuntimeError` if `MOCK_MODE=false` and any checkpoint is missing.
- **Why the live dashboard you used returned mock outputs:** During the earlier read-only Status Audit, a temporary daemon (`task-538`) was left running on `http://127.0.0.1:15173` -> `http://127.0.0.1:18000` with `$env:MOCK_MODE = "true"` (and per your `"dont kill the terminal"` instruction, it remained running). Inspecting `%TEMP%\audit_gw_step5\audit5.db` directly confirms all 5 uploads (`sample_aerial.jpg` x2, `images (1).jfif`, `download.jfif`, `images (18).jfif`) hit that `MOCK_MODE=true` backend (`mock_mode = 1` on every row):
  ```text
  ('0fd5e771-...', 'sample_aerial.jpg', 6, 'HIGH', 1, '2026-12-04T11:50:55.571112Z')
  ('52c9505a-...', 'sample_aerial.jpg', 6, 'HIGH', 1, '2026-12-04T11:53:25.686123Z')
  ('7463aa3f-...', 'images (1).jfif',    6, 'HIGH', 1, '2026-12-04T11:54:48.452394Z')
  ('02ef09c2-...', 'download.jfif',      6, 'HIGH', 1, '2026-12-04T11:56:22.328714Z')
  ('1b63e16c-...', 'images (18).jfif',   6, 'HIGH', 1, '2026-12-04T11:57:01.506830Z')
  ```

### A3. Model Files Inventory
- `D:\final_year_dl_project\models\damage_classifier\class_names.json` (`73 bytes`, `2026-12-04 17:13:00`): `["no_damage", "minor_damage", "major_damage", "destroyed"]`
- `D:\final_year_dl_project\models\building_detector\best.pt`: **MISSING** (no training logs or `metrics.json`)
- `D:\final_year_dl_project\models\damage_classifier\best.pt`: **MISSING** (no training logs or `metrics.json`)
- `D:\final_year_dl_project\models\survivor_detector\best.pt` & `config.json`: **MISSING** (no training logs or `metrics.json`)
- `D:\final_year_dl_project\.cache\ultralytics\yolov8s.pt` (`22,588,772 bytes`, `2026-12-04 17:15:56`): un-fine-tuned COCO pretrained weights only.
- `runs/`: **does not exist**.
- **GPU check:** `nvidia-smi: not found`, `torch.cuda.is_available(): False` (`torch 2.15.0+cpu`).

### A4 & A6. Direct Pipeline Execution on 5 Different Images + Timings
Tested 5 distinct images (`media_1796385769839_01a81c9e.jpg`, a `visdrone_val` JPG, a `sard_val` JPG, an `xbd_test` PNG, and an `xbd_val` PNG):
- **`MOCK_MODE=false`:**
  - `DamagePipeline(...).load()` -> `RuntimeError("Cannot start damage-service with MOCK_MODE=false; missing checkpoint/config files: ['...building_detector\\best.pt', '...damage_classifier\\best.pt']")`
  - `SurvivorPipeline(...).load()` -> `RuntimeError("Cannot start survivor-service with MOCK_MODE=false; missing files: ['...survivor_detector\\best.pt', '...survivor_detector\\config.json']")`
- **`MOCK_MODE=true` (direct Python call):**
  - All 5 images returned the **exact same constant** `building_count=1`, `worst_class="major_damage"`, `detector_confidence=0.88`, `class_probs={'no_damage': 0.05, 'minor_damage': 0.15, 'major_damage': 0.65, 'destroyed': 0.15}`, and `survivor count=1`, `confidence=0.81`.
  - **10-run median inference latency (mock):** `0.045 ms` (damage), `0.009 ms` (survivor).
  - **Real CPU model inference timing:** **NOT TESTED** (no trained or smoke-test `.pt` checkpoints exist yet).

### A5. Serving vs Training Preprocessing Comparison
- **Crop padding:** Training (`ml/data/prepare_xbd.py:72-95`) = `15%` (`pad_ratio=0.15`); Serving (`services/damage_service/app/inference.py:51-69`) = `15%` (`pad_ratio=0.15`). **Match.**
- **Classifier resize & normalization:** Training (`ml/training/train_damage_classifier.py:209-214`) = `Resize((224, 224))`, `ToTensor()`, `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`; Serving (`services/damage_service/app/inference.py:94-100`) = identical. **Match.**
- **Class order:** Training, `class_names.json`, `contracts.py`, and serving all use `["no_damage", "minor_damage", "major_damage", "destroyed"]`, enforced by assertion in `DamagePipeline.load()`. **Match.**
- **Color space / EXIF:** Serving (`validate_and_open_image`) applies `ImageOps.exif_transpose(img).convert("RGB")`, passes BGR numpy array to Ultralytics YOLO, and passes RGB PIL crops to ResNet50. **Match.**

---

## 2. Suspected Cause Verdicts (`S1`–`S6`) & Other Defects

| Suspected Cause | Verdict | Evidence |
| --- | --- | --- |
| **S1. Mock/hardcoded inference active** | **CONFIRMED** | Running daemon `task-538` used `MOCK_MODE=true` (`audit5.db` has `mock_mode=1` for all 5 rows); `inference.py` returned constant `0.88 / 0.65 / 0.81` and fixed relative boxes (`0.2..0.6`, `0.4..0.52`). |
| **S2. Checkpoints missing / silent fallback** | **PARTIAL (Missing CONFIRMED; Silent fallback RULED OUT)** | All 3 trained `.pt` checkpoints + `survivor_detector/config.json` are **MISSING**. There is **no** silent fallback: `MOCK_MODE=false` fails loudly with `RuntimeError`. |
| **S3. Classifier gets whole image instead of crops** | **RULED OUT** (code); **NOT TESTED** (live) | `services/damage_service/app/inference.py:243-251` crops each YOLO box with `0.15` padding and classifies crops in one batch. Real inference hasn't run yet because checkpoints are missing. |
| **S4. Out-of-domain photo not rejected/warned** | **CONFIRMED** | Neither `damage-service` nor `gateway` performs aerial/nadir suitability checks; no `"warning"` field or `"UNRELIABLE"` priority level exists. |
| **S5. Survivor detector lacks min-size / context filter** | **CONFIRMED** | `services/survivor_service/app/inference.py` applies only `conf` + NMS, with no minimum box pixel size relative to image size. (In your screenshot, the box on the window was the hardcoded mock box `[0.4w, 0.4h, 0.46w, 0.52h]`, not a real model detection.) |
| **S6. Class order mismatch** | **RULED OUT** | Training, `class_names.json`, `contracts.py`, and serving all match `["no_damage", "minor_damage", "major_damage", "destroyed"]`. |

### Additional Confirmed Defects (from screenshot & code inspection)
1. **Mock banner scrolled off-screen & not bright red:** `.mock-banner` (`frontend/src/styles.css:117`) is static amber (`#854d0e`) above the top bar, so scrolling to `Scene Inspection` hides it completely, and individual cards/rows don't display a `MOCK` tag.
2. **Unreadable annotation text:** `services/gateway/app/annotate.py:39-64` draws raw colored OpenCV text (`fontScale=0.45`) directly on blue sky/roofs with no filled background box or image-scaled font size.
3. **Duplicate uploads create duplicate DB rows:** `services/gateway/app/db.py` has no `file_sha256` column or deduplication (`duplicate_of`), so uploading `sample_aerial.jpg` twice created two identical rows.
4. **Priority tie-break missing:** `services/gateway/app/db.py:130-136` sorts only by `(priority_score DESC, created_at DESC)` instead of `(score, destroyed_count, major_damage_count, survivor_count, created_at)`.
5. **Frontend file input not reset on submit:** `frontend/src/App.jsx:273` calls `setFile(null)` without resetting the `<input type="file">` ref.

---

## 3. Plain-Language Root Cause & Required Decision Before Phase B

**Single root cause:**  
All datasets are downloaded and prepared, **but none of the three deep learning models have been trained yet** (`models/*/*.pt` do not exist, and this machine has no CUDA GPU). Meanwhile, the temporary dashboard running from the earlier audit (`task-538`) had `MOCK_MODE=true` enabled, which returns fixed placeholder numbers (`0.88`, `0.65`, `0.81`) for every image regardless of content — while its top amber banner scrolled out of view when you scrolled down to inspect the image.

### Exact Steps to Train Real Checkpoints on Google Colab (Free T4 GPU)

1. Open Google Colab (`https://colab.research.google.com`) -> `Runtime` -> `Change runtime type` -> **`T4 GPU`**.
2. Upload/open the 3 notebooks already generated in this repository:
   - `notebooks/colab_train_building_detector.ipynb`
   - `notebooks/colab_train_damage_classifier.ipynb`
   - `notebooks/colab_train_survivor_detector.ipynb`
3. Each notebook runs the exact repository scripts:
   - Data prep: `python -m ml.data.prepare_xbd`, `python -m ml.data.prepare_visdrone`, `python -m ml.data.prepare_sard`
   - Training:
     - `python -m ml.training.train_building_detector --config ml/training/configs/building_detector.yaml`
     - `python -m ml.training.train_damage_classifier --config ml/training/configs/damage_classifier.yaml`
     - `python -m ml.training.train_survivor_detector --config ml/training/configs/survivor_detector.yaml`
4. Colab saves checkpoints & reports to Google Drive under `/content/drive/MyDrive/disaster_ai_outputs/models/...`.
5. Download and copy them into your local repo at:
   - `models/building_detector/best.pt`
   - `models/damage_classifier/best.pt` (alongside existing `models/damage_classifier/class_names.json`)
   - `models/survivor_detector/best.pt` and `models/survivor_detector/config.json`

---

## 4. Decision Needed Before Phase B

Because **no real trained checkpoints exist on this machine** (and no CUDA GPU is available locally), please confirm how you want me to proceed into **Phase B**:

1. **Option 1 (Recommended — follows the project's No-GPU Rule):**  
   Implement all **Phase B fixes (`B1`–`B9`)** right now (sticky red `MOCK MODE: predictions are NOT real` banner, deterministic image-hash-varying mock fallback only when `MOCK_MODE=true`, out-of-domain aerial suitability guard with `UNRELIABLE` warning, survivor min-box-size filter + tiled option, priority tie-breaking, SHA-256 duplicate `duplicate_of` detection + `re_analyze`, high-contrast filled annotation labels + `object-fit: contain`, `App.jsx` input reset), **AND** run the 1-epoch CPU smoke tests (`<= 50` samples, clearly labeled `SMOKE-TEST WEIGHTS, NOT ACCURATE`) so `MOCK_MODE=false` also runs real PyTorch/YOLOv8/ResNet50 tensor inference and Phase C verification tests pass immediately while waiting for your Colab T4 weights.
2. **Option 2:**  
   Implement all **Phase B fixes (`B1`–`B9`)** and keep `MOCK_MODE=true` (with the sticky red banner and hash-varying mock outputs) until you run the Colab notebooks and place the real `best.pt` weights into `models/`.
