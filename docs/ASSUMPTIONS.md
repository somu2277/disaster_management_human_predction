# Architectural & Engineering Assumptions

This file documents decisions made where requirements left room for implementation judgment (Rule R7).

1. **Host Python Version (`3.13.2`) vs Docker Python (`3.11-slim`):**
   - Preflight confirmed only Python `3.13.2` is installed on the Windows host (`py -0p`).
   - All host per-service virtual environments use Python `3.13.2`, while Dockerfiles target `python:3.11-slim` as specified. Code avoids version-specific features incompatible with Python 3.11+.

2. **Disk Space Management (`C:` vs `D:`):**
   - Preflight showed `C:` has `12.47 GB` free while `D:` has `206.57 GB` free.
   - To avoid exhausting `C:` during dependency installation and dataset downloads, pip cache (`PIP_CACHE_DIR`), Ultralytics/Torch caches, virtual environments, datasets, and logs are kept inside `D:\final_year_dl_project\`.

3. **No CUDA GPU on Local Machine:**
   - Preflight confirmed `nvidia-smi` is unavailable and `torch.cuda.is_available()` is `False`.
   - Following the No-GPU rule in Section 8, full model training is NOT run on CPU. Instead, 1-epoch CPU smoke tests on <= 50 samples validate the training scripts and produce clearly labeled smoke-test weights (`SMOKE-TEST WEIGHTS, NOT ACCURATE`), and `notebooks/colab_train_*.ipynb` notebooks are generated for full T4 GPU training on Google Colab.

4. **Shared Contract Package (`shared/`):**
   - Implemented as an editable local package (`disaster-shared`) installed into each service's `.venv` and `ml/.venv` so every service shares identical Pydantic v2 schemas and fixed class orderings without code duplication.

5. **Priority Score Edge Cases:**
   - Formula: `priority = min(10, max(severity_points over buildings) + min(3, survivor_count))`.
   - When `building_count == 0` (or `damage` service is unavailable), `max(severity_points)` defaults to `0`.
   - When `survivors` service is unavailable, `survivor_count` defaults to `0`.
   - Priority levels: `0-2` = `LOW`, `3-5` = `MEDIUM`, `6-8` = `HIGH`, `9-10` = `CRITICAL`.

6. **Docker Absence on Host:**
   - `docker` CLI is not installed on the local machine. `Dockerfile`s and `docker-compose.yml` are still authored cleanly in Phase 11, and local execution is verified via `scripts/run_all.ps1`.

7. **xBD Labeled Test Split (`tunguz/xview2-challenge-dataset-train-and-test`):**
   - Inspection of the downloaded `tunguz/xview2-challenge-dataset-train-and-test` archive revealed that `test/test/images/` contains 1,866 unlabeled competition test images (`test_post_*.png`, `test_pre_*.png`) with no `labels/` directory, while `train/train/` contains 2,799 labeled pre+post pairs across 10 disaster events.
   - To enable real quantitative evaluation on an untouched test split with zero crop, image, or disaster-event leakage while still retaining all 4 damage classes (`no_damage`, `minor_damage`, `major_damage`, `destroyed`), `ml/data/prepare_xbd.py` performs an event-grouped split: `val` = `{hurricane-florence, santa-rosa-wildfire}`, `test` = `{hurricane-matthew, midwest-flooding}`, and `train` = the remaining 6 disaster events. Unlabeled `test/test/images/*_post_*.png` files are also copied to `data/processed/xbd_buildings/images/competition_test/` for qualitative/E2E inference.

8. **GPS Resolution Order in Gateway:**
   - EXIF GPS tags are parsed first (`source="exif"`). If EXIF GPS is absent and valid `lat`/`lon` form fields are provided, `source="manual"` is used. Otherwise `lat=None, lon=None, source="none"`.

9. **Colab T4 Free-Tier Training Schedule:**
   - Full GPU training was executed on Google Colab T4 GPUs within free-tier session time/quota limits using:
     - `damage_classifier`: `phase1=4`, `phase2=6` (`10` epochs total), `batch=64`, `image_size=224`.
     - `survivor_detector`: `stage1_visdrone=15`, `stage2_sard=15` (`imgsz=640`, `batch=16`), resumed across two Colab accounts via atomic Drive epoch checkpoints.
     - `building_detector`: `epochs=25`, `imgsz=640`, `batch=16`.

10. **Survivor Confidence Threshold Selection (`0.02`):**
    - `ml/training/train_survivor_detector.py` automatically selected `confidence_threshold = 0.02` on SARD validation using the rule `maximize recall subject to precision >= 0.5` (`val_precision=0.5021`, `val_recall=0.9275`). This threshold is preserved unchanged in `models/survivor_detector/config.json` so inference reflects the trained pipeline behavior without silent post-hoc tuning, while its low-confidence false-positive tradeoff is documented in `LIMITATIONS_AND_REQUIREMENTS.md`.

11. **Local Host Port Overrides for Verification:**
    - Because host ports `127.0.0.1:8000` and `::1:5173` were already occupied by unrelated processes on the local Windows machine, real-mode multi-service integration verification ran via documented env-var port overrides (`19100` gateway, `19101` damage-service, `19102` survivor-service, `15175` frontend) with `MOCK_MODE` unset.


