# System Architecture

This system is structured as three independent FastAPI microservices plus a React/Leaflet frontend dashboard and an offline YAML-driven ML training pipeline.

## Microservices Topology

```mermaid
flowchart LR
    U[Browser: React + Vite + Leaflet<br/>:5173 dev / :8080 docker] -->|HTTP JSON / Multipart| GW[gateway :8000<br/>EXIF GPS, Priority, SQLite, Annotation]
    GW -->|async httpx POST /predict<br/>30s timeout, 2 retries| DMG[damage-service :8001<br/>YOLOv8s Building Detector +<br/>ResNet50 Damage Classifier]
    GW -->|async httpx POST /detect<br/>30s timeout, 2 retries| SURV[survivor-service :8002<br/>Two-Stage YOLOv8s Person Detector]
    GW --> DB[(SQLite: data/gateway.db)]
    GW --> FS[(Uploads & Annotated Images:<br/>data/uploads/)]
```

## Request Lifecycle (`POST /api/analyze`)

```mermaid
sequenceDiagram
    participant UI as Frontend / Client
    participant GW as gateway (:8000)
    participant DMG as damage-service (:8001)
    participant SURV as survivor-service (:8002)

    UI->>GW: POST /api/analyze (image + optional lat/lon)
    GW->>GW: Validate JPEG/PNG (<=25MB, <=8000px) & extract EXIF GPS
    par Concurrent inference calls
        GW->>DMG: POST /predict (multipart image)
        DMG-->>GW: Buildings + 4-class severity probs
    and
        GW->>SURV: POST /detect (multipart image)
        SURV-->>GW: Person detections + confidences
    end
    GW->>GW: Compute deterministic priority (0..10) & render annotated image
    GW->>GW: Persist record to SQLite + disk
    GW-->>UI: JSON AnalyzeResponse (degrades gracefully if 1 service is down)
```

## Shared Contract Principle

All service boundaries import Pydantic v2 models and canonical constants (`DAMAGE_CLASSES`, `SEVERITY_POINTS`) from the editable `shared/` (`disaster-shared`) package so request/response schemas and class orderings never drift.
