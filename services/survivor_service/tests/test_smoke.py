from fastapi.testclient import TestClient

from app.main import app


def test_survivor_health_scaffold() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["service"] == "survivor-service"
