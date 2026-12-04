"""Damage service FastAPI scaffold (full implementation in Phase 7)."""

from fastapi import FastAPI

from disaster_shared import HealthResponse

app = FastAPI(title="Building Damage Service", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="damage-service",
        model_loaded=False,
        mock_mode=False,
        versions={},
    )
