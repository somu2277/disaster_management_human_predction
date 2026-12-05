FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY shared /app/shared
COPY services/damage_service/requirements.txt /tmp/dmg_req.txt
COPY services/survivor_service/requirements.txt /tmp/surv_req.txt
COPY services/gateway/requirements.txt /tmp/gw_req.txt

RUN grep -vE '^(-e |#|pytest|ruff|[[:space:]]*$)' /tmp/dmg_req.txt > /tmp/dmg_clean.txt \
    && grep -vE '^(-e |#|pytest|ruff|[[:space:]]*$)' /tmp/surv_req.txt > /tmp/surv_clean.txt \
    && grep -vE '^(-e |#|pytest|ruff|[[:space:]]*$)' /tmp/gw_req.txt > /tmp/gw_clean.txt \
    && pip install --no-cache-dir \
       --extra-index-url https://download.pytorch.org/whl/cpu \
       -r /tmp/dmg_clean.txt -r /tmp/surv_clean.txt -r /tmp/gw_clean.txt \
    && pip install --no-cache-dir /app/shared

COPY services/damage_service/app /app/services/damage_service/app
COPY services/survivor_service/app /app/services/survivor_service/app
COPY services/gateway/app /app/services/gateway/app
COPY models /app/models
COPY start_hf.sh /app/start_hf.sh

RUN sed -i 's/\r$//' /app/start_hf.sh \
    && chmod +x /app/start_hf.sh \
    && useradd -m -u 1000 user \
    && mkdir -p /app/data/uploads /tmp/Ultralytics /tmp/matplotlib \
    && chown -R 1000:1000 /app /tmp/Ultralytics /tmp/matplotlib

USER user

ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    MOCK_MODE=false \
    LOG_LEVEL=INFO \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    BUILDING_DETECTOR_WEIGHTS=/app/models/building_detector/best.pt \
    DAMAGE_CLASSIFIER_WEIGHTS=/app/models/damage_classifier/best.pt \
    DAMAGE_CLASS_NAMES_PATH=/app/models/damage_classifier/class_names.json \
    SURVIVOR_DETECTOR_WEIGHTS=/app/models/survivor_detector/best.pt \
    SURVIVOR_DETECTOR_CONFIG=/app/models/survivor_detector/config.json \
    BUILDING_CONF_THRESHOLD=0.25 \
    BUILDING_CROP_PADDING=0.15 \
    TILED_INFERENCE=false \
    DAMAGE_SERVICE_URL=http://127.0.0.1:8001 \
    SURVIVOR_SERVICE_URL=http://127.0.0.1:8002 \
    DATABASE_URL=sqlite:////app/data/gateway.db \
    UPLOAD_DIR=/app/data/uploads \
    CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173 \
    CORS_ORIGIN_REGEX=^https://.*\.vercel\.app$ \
    BRIEFING_ENABLED=false

EXPOSE 7860

CMD ["/app/start_hf.sh"]
