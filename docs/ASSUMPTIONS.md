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
