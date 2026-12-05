# Microservice API Contracts

Single source of truth for schemas: [shared/disaster_shared/contracts.py](../shared/disaster_shared/contracts.py).

Fixed damage class ordering: `["no_damage", "minor_damage", "major_damage", "destroyed"]`.

---

## 1. Gateway (`:8000`)

- `GET /api/health` -> aggregates downstream `/health` responses from `damage-service` and `survivor-service`, and includes `briefing: {"enabled": bool, "key_present": bool, "last_status": str | null}` (never the API key).

### `GET /api/results/{id}/briefing?include_location=false`
Returns a rescue-team situation briefing generated either by Groq (if `BRIEFING_ENABLED=true`, valid `GROQ_API_KEY`/`GROQ_MODEL`, and validated) or by the deterministic local template fallback:

```json
{
  "id": "...",
  "text": "...",
  "source": "groq|template",
  "model": "openai/gpt-oss-20b",
  "fallback_reason": null,
  "validated": true,
  "generated_at": "2026-12-04T12:17:00Z"
}
```
`fallback_reason` is one of: `null`, `"disabled"`, `"no_key"`, `"timeout"`, `"rate_limited"`, `"auth_error"`, `"network_error"`, `"validation_failed"`, `"empty_response"`.

```json
{
  "status": "ok",
  "service": "gateway",
  "mock_mode": false,
  "services": {
    "damage_service": { "status": "ok", "model_loaded": true, "mock_mode": false, "versions": {} },
    "survivor_service": { "status": "ok", "model_loaded": true, "mock_mode": false, "versions": {} }
  }
}
```

### `POST /api/analyze`
Multipart form upload:
- `file` (required): JPEG or PNG, max `25 MB`, max side `8000 px`.
- `lat` (optional float, `-90..90`), `lon` (optional float, `-180..180`).

Behavior:
1. Extracts EXIF GPS DMS tags (`source: "exif"`), falls back to manual `lat`/`lon` (`source: "manual"`), or sets `lat: null, lon: null, source: "none"` (never fabricated).
2. Calls `damage-service` and `survivor-service` concurrently (`30s` timeout, `2` retries).
3. If one downstream service fails, keeps the other result and returns `{"status": "unavailable", "error": "..."}` for the failed branch.
4. Priority score (`0..10`):
   - `severity_points = {no_damage: 0, minor_damage: 2, major_damage: 5, destroyed: 7}`
   - `score = min(10, max(severity_points) + min(3, survivor_count))`
   - Levels: `0-2` `LOW`, `3-5` `MEDIUM`, `6-8` `HIGH`, `9-10` `CRITICAL`.

### `GET /api/results?limit=50&offset=0`
Returns paginated summaries sorted by `priority_score` descending, then `created_at` descending.

### `GET /api/results/{id}`
Returns the full stored `AnalyzeResponse` JSON for a prior analysis.

### `GET /api/results/{id}/annotated`
Returns the JPEG annotated image with damage-colored building boxes and purple survivor boxes.

---

## 2. Damage Service (`:8001`)

- `GET /health` -> `{"status": "ok", "service": "damage-service", "model_loaded": true, "mock_mode": false, "versions": {...}}`
- `GET /version` -> model names, checkpoint hashes, training date, and fixed `class_names`.
- `POST /predict` (`file` upload) -> runs YOLOv8 building detection (`conf >= 0.25`, NMS), crops with `15%` context padding, classifies all crops in one ResNet50 batch. Zero buildings returns `building_count: 0` cleanly.

---

## 3. Survivor Service (`:8002`)

- `GET /health` -> `{"status": "ok", "service": "survivor-service", "model_loaded": true, "mock_mode": false, "versions": {...}}`
- `GET /version` -> model name, checkpoint hash, training date, `class_names: ["person"]`.
- `POST /detect` (`file` upload) -> runs YOLOv8 person detection using the validation-tuned confidence threshold saved in `models/survivor_detector/config.json` (and optional SAHI-style `TILED_INFERENCE=true`).
