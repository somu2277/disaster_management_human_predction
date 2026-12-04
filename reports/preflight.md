# Phase 0: Preflight Report

Generated: 2026-12-04T10:31:00+05:30

## System Environment

| Check | Result | Notes |
| --- | --- | --- |
| Operating System | Microsoft Windows NT 10.0.26300.0 | Windows (PowerShell) |
| Python | `3.13.2` (`C:\Users\DELL\AppData\Local\Programs\Python\Python313\python.exe`) | Only Python 3.13 installed (`py -0p` shows no 3.10/3.11; Docker uses `python:3.11-slim`) |
| pip | `26.2.1` | Verified via `python -m pip --version` |
| Git | `2.54.0.windows.1` | Available |
| Docker | Not found | Packaging will still include Dockerfiles + `docker-compose.yml`, and local verification will use `scripts/run_all.ps1` |
| Node.js / npm | Node `v24.13.0`, npm `11.6.2` | Available for React/Vite frontend |
| NVIDIA GPU (`nvidia-smi`) | Not found | No NVIDIA GPU driver detected |
| PyTorch CUDA (`torch.cuda.is_available()`) | `False` (`torch 2.10.0+cpu`, `device_count: 0`) | **No CUDA GPU** -> Follow the No-GPU rule in Phases 4, 5, and 6 (CPU smoke tests + Colab notebooks) |
| RAM | Total: `16,454,352 KB` (~15.69 GB), Free: `2,436,604 KB` (~2.32 GB at check time) | Sufficient for CPU inference and smoke tests |
| Disk Space (`C:`) | Free: `12.47 GB` (Used: `199.18 GB`) | Low free space on `C:` — redirect pip/ML caches to `D:\final_year_dl_project\.cache` |
| Disk Space (`D:`) | Free: `206.57 GB` (Used: `37.57 GB`) | Sufficient for datasets (~15-20 GB archives + extracted copies) |
| Internet Access | OK (`HEAD https://pypi.org` -> HTTP `200`) | Available |
| Kaggle Credentials (`KAGGLE_USERNAME`/`KAGGLE_KEY`) | `not found` | Checked environment variables |
| Kaggle Credentials (`~/.kaggle/kaggle.json`) | `not found` | Checked `%USERPROFILE%\.kaggle\kaggle.json` |
| Kaggle Credentials (`~/.kaggle/access_token`) | `not found` | Checked `%USERPROFILE%\.kaggle\access_token` |

## Gate Evaluation

- **Status:** PASSED
- **Findings requiring user action in Phase 2 / Phase 5:**
  1. **No CUDA GPU detected:** Per Section 8 (No-GPU rule), Phases 4–6 will execute 1-epoch CPU smoke tests on <= 50 samples to validate training pipelines and produce `SMOKE-TEST WEIGHTS, NOT ACCURATE`, alongside Google Colab notebooks (`notebooks/colab_train_*.ipynb`) for full GPU training.
  2. **Kaggle credentials not found:** Will stop Kaggle downloads (`xBD`, `SARD`) in Phase 2 and request credentials before running them.
  3. **`C:` drive has 12.47 GB free:** All virtualenvs, caches, datasets, and outputs will reside on `D:\final_year_dl_project`.
