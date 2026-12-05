#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS_DIR="$REPO_ROOT/logs"
mkdir -p "$LOGS_DIR"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  source "$REPO_ROOT/.env"
  set +a
fi

export MOCK_MODE="${MOCK_MODE:-false}"
export BUILDING_DETECTOR_WEIGHTS="$REPO_ROOT/models/building_detector/best.pt"
export DAMAGE_CLASSIFIER_WEIGHTS="$REPO_ROOT/models/damage_classifier/best.pt"
export DAMAGE_CLASS_NAMES_PATH="$REPO_ROOT/models/damage_classifier/class_names.json"
export SURVIVOR_DETECTOR_WEIGHTS="$REPO_ROOT/models/survivor_detector/best.pt"
export SURVIVOR_DETECTOR_CONFIG="$REPO_ROOT/models/survivor_detector/config.json"
export DATABASE_URL="sqlite:///$REPO_ROOT/data/gateway.db"
export UPLOAD_DIR="$REPO_ROOT/data/uploads"
export DAMAGE_SERVICE_URL="http://127.0.0.1:8001"
export SURVIVOR_SERVICE_URL="http://127.0.0.1:8002"
export VITE_API_URL="http://127.0.0.1:8000"

PIDS=()
cleanup() {
  echo "Stopping services..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

(cd "$REPO_ROOT/services/damage_service" && ./.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 >"$LOGS_DIR/damage_service.log" 2>&1) &
PIDS+=($!)

(cd "$REPO_ROOT/services/survivor_service" && ./.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8002 >"$LOGS_DIR/survivor_service.log" 2>&1) &
PIDS+=($!)

(cd "$REPO_ROOT/services/gateway" && ./.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 >"$LOGS_DIR/gateway.log" 2>&1) &
PIDS+=($!)

(cd "$REPO_ROOT/frontend" && npm run dev -- --host 127.0.0.1 --port 5173 >"$LOGS_DIR/frontend.log" 2>&1) &
PIDS+=($!)

echo "Services started (PIDs: ${PIDS[*]}). Dashboard: http://127.0.0.1:5173"
wait
