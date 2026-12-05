# Setup Guide (Windows & Cross-Platform)

## 1. Prerequisites
- Python `3.10+` (verified locally on `3.13.2`; Docker targets `python:3.11-slim`)
- Node.js `18+` & npm (`v24.13.0` / `11.6.2` verified)
- Git
- Optional: Docker Desktop (`docker compose up` if installed)
- Optional: NVIDIA CUDA GPU (or free Google Colab T4 GPU for model training via `notebooks/`)

## 2. Environment Configuration
1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Keep `MOCK_MODE=false` for real inference (only set `MOCK_MODE=true` explicitly during UI/API development when checkpoints are absent).
3. **(Optional) Groq Situation Briefing:**
   - Leave `BRIEFING_ENABLED=false` to run 100% locally using the deterministic template briefing (no Groq key or internet needed).
   - To enable AI-written summaries from structured counts: create a free Groq account at `console.groq.com`, generate an API key, set `GROQ_API_KEY=...` in `.env` (**never commit `.env`**), set `GROQ_MODEL=openai/gpt-oss-20b` (or another text model ID returned by `GET /openai/v1/models`), and set `BRIEFING_ENABLED=true`.
   - Keep `BRIEFING_SEND_LOCATION=false` unless you explicitly want rounded (3-decimal) coordinates included in the briefing prompt.

## 3. Install Per-Service Virtual Environments (Windows PowerShell)
```powershell
foreach ($svc in @("services\gateway", "services\damage_service", "services\survivor_service", "ml")) {
  python -m venv "$svc\.venv"
  & "$svc\.venv\Scripts\python.exe" -m pip install --upgrade pip
  Push-Location $svc
  & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
  Pop-Location
}
Push-Location frontend
npm install
Pop-Location
```

## 4. Prepare Datasets & Train Models
1. Configure Kaggle credentials (`~/.kaggle/access_token`, `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` + `KAGGLE_KEY`).
2. Run downloaders & prep scripts from `ml/.venv`:
   ```powershell
   .\ml\.venv\Scripts\python.exe -m ml.data.download_visdrone
   .\ml\.venv\Scripts\python.exe -m ml.data.download_sard
   .\ml\.venv\Scripts\python.exe -m ml.data.download_xbd
   .\ml\.venv\Scripts\python.exe -m ml.data.prepare_visdrone
   .\ml\.venv\Scripts\python.exe -m ml.data.prepare_sard
   .\ml\.venv\Scripts\python.exe -m ml.data.prepare_xbd
   ```
3. Train checkpoints (on CUDA GPU locally, or using `notebooks/colab_train_*.ipynb` on Google Colab T4) so `models/building_detector/best.pt`, `models/damage_classifier/best.pt`, `models/survivor_detector/best.pt`, and `models/survivor_detector/config.json` exist.

## 5. Run Services Locally
```powershell
.\scripts\run_all.ps1
# Or on Linux/macOS:
./scripts/run_all.sh
```
Open `http://127.0.0.1:5173` in your browser. To stop: `.\scripts\run_all.ps1 -Stop`.
