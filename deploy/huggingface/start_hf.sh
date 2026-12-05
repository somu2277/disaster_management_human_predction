#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/tmp/Ultralytics}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

mkdir -p /app/data/uploads "${YOLO_CONFIG_DIR}" "${MPLCONFIGDIR}"

DMG_PID=""
SURV_PID=""
GW_PID=""

cleanup() {
  for pid in "${GW_PID}" "${SURV_PID}" "${DMG_PID}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

echo "[hf-boot] Starting damage-service on 127.0.0.1:8001..."
(
  cd /app/services/damage_service
  exec uvicorn app.main:app --host 127.0.0.1 --port 8001
) &
DMG_PID=$!

echo "[hf-boot] Starting survivor-service on 127.0.0.1:8002..."
(
  cd /app/services/survivor_service
  exec uvicorn app.main:app --host 127.0.0.1 --port 8002
) &
SURV_PID=$!

wait_for_health() {
  local name="$1"
  local url="$2"
  local pid="$3"
  for _ in $(seq 1 90); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "[hf-boot] ERROR: ${name} exited before becoming healthy." >&2
      return 1
    fi
    if curl -fsS "${url}" >/dev/null 2>&1; then
      echo "[hf-boot] ${name} is healthy."
      return 0
    fi
    sleep 1
  done
  echo "[hf-boot] WARN: ${name} did not report healthy within 90s; continuing startup." >&2
  return 0
}

wait_for_health "damage-service" "http://127.0.0.1:8001/health" "${DMG_PID}"
wait_for_health "survivor-service" "http://127.0.0.1:8002/health" "${SURV_PID}"

LISTEN_PORT="${PORT:-7860}"
echo "[hf-boot] Starting gateway on 0.0.0.0:${LISTEN_PORT}..."
(
  cd /app/services/gateway
  exec uvicorn app.main:app --host 0.0.0.0 --port "${LISTEN_PORT}"
) &
GW_PID=$!

wait "${GW_PID}"
