from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app


def test_gateway_health_scaffold() -> None:
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["health"] == "/api/health"

        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["service"] == "gateway"


def test_gateway_cors_origin_regex_setting() -> None:
    cfg = Settings(cors_origin_regex=r"^https://.*\.vercel\.app$")
    assert cfg.cors_origin_regex == r"^https://.*\.vercel\.app$"
