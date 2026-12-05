FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY shared /app/shared
COPY services/survivor_service/requirements.txt /app/requirements.txt

RUN sed 's|-e ../../shared|-e /app/shared|' /app/requirements.txt > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt

COPY services/survivor_service/app /app/app

ENV PYTHONUNBUFFERED=1
EXPOSE 8002

HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD curl -fsS http://127.0.0.1:8002/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
