"""Survivor service FastAPI scaffold (full implementation in Phase 8)."""

from fastapi import FastAPI

from disaster_shared import HealthResponse

app = FastAPI(title="Survivor Detection Service", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="survivor-service",
        model_loaded=False,
        mock_mode=False,
        versions={},
    )
