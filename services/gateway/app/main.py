"""Gateway FastAPI scaffold (full implementation in Phase 9)."""

from fastapi import FastAPI

from disaster_shared import GatewayHealthResponse, ServiceHealthSummary

app = FastAPI(title="Disaster Response Gateway", version="0.1.0")


@app.get("/api/health", response_model=GatewayHealthResponse)
def health() -> GatewayHealthResponse:
    return GatewayHealthResponse(
        status="degraded",
        mock_mode=False,
        services={
            "damage_service": ServiceHealthSummary(
                status="unavailable", error="Not started"
            ),
            "survivor_service": ServiceHealthSummary(
                status="unavailable", error="Not started"
            ),
        },
    )
