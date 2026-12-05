"""Unit, EXIF, priority, contract, and partial-failure tests for gateway (Phase 9)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from app.gps import resolve_gps
from app.main import create_app
from app.priority import compute_priority
from disaster_shared import (
    AnalyzeResponse,
    BuildingDetection,
    DamageCounts,
    DamageGatewaySection,
    SurvivorGatewaySection,
)


def _make_jpeg_with_exif(lat: float = 15.8281, lon: float = 78.0373) -> bytes:
    """Create a JPEG image containing valid EXIF GPSInfo DMS tags."""
    img = Image.new("RGB", (128, 128), color=(80, 110, 140))
    exif = Image.Exif()

    def _to_dms(val: float):
        v = abs(val)
        d = int(v)
        m_float = (v - d) * 60.0
        m = int(m_float)
        s = round((m_float - m) * 60.0, 4)
        return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(int(s * 10000), 10000))

    exif[34853] = {
        1: "N" if lat >= 0 else "S",
        2: _to_dms(lat),
        3: "E" if lon >= 0 else "W",
        4: _to_dms(lon),
    }
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _make_plain_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def test_exif_gps_and_manual_and_none() -> None:
    raw_exif = _make_jpeg_with_exif(15.8281, -78.0373)
    gps_exif = resolve_gps(raw_exif)
    assert gps_exif.source == "exif"
    assert gps_exif.lat == pytest.approx(15.8281, abs=1e-4)
    assert gps_exif.lon == pytest.approx(-78.0373, abs=1e-4)

    raw_plain = _make_plain_jpeg()
    gps_manual = resolve_gps(raw_plain, manual_lat=17.385, manual_lon=78.4867)
    assert gps_manual.source == "manual"
    assert gps_manual.lat == pytest.approx(17.385, abs=1e-4)

    gps_none = resolve_gps(raw_plain)
    assert gps_none.source == "none"
    assert gps_none.lat is None and gps_none.lon is None


def test_priority_scoring_deterministic() -> None:
    dmg = DamageGatewaySection(
        status="ok",
        building_count=1,
        counts=DamageCounts(destroyed=1),
        worst_class="destroyed",
        buildings=[
            BuildingDetection(
                bbox=[0, 0, 10, 10],
                detector_confidence=0.9,
                damage_class="destroyed",
                class_probs={
                    "no_damage": 0.0,
                    "minor_damage": 0.0,
                    "major_damage": 0.1,
                    "destroyed": 0.9,
                },
            )
        ],
    )
    surv = SurvivorGatewaySection(status="ok", count=5, detections=[])
    pr = compute_priority(dmg, surv)
    assert pr.score == 10
    assert pr.level == "CRITICAL"
    assert "capped at +3" in pr.explanation


def test_gateway_analyze_and_partial_failure(tmp_path: Path) -> None:
    def _build_client(survivor_down: bool) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/predict":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "building_count": 1,
                        "counts": {"no_damage": 0, "minor_damage": 0, "major_damage": 1, "destroyed": 0},
                        "worst_class": "major_damage",
                        "buildings": [
                            {
                                "bbox": [10.0, 10.0, 50.0, 50.0],
                                "detector_confidence": 0.91,
                                "damage_class": "major_damage",
                                "class_probs": {
                                    "no_damage": 0.05,
                                    "minor_damage": 0.1,
                                    "major_damage": 0.75,
                                    "destroyed": 0.1,
                                },
                            }
                        ],
                        "model_versions": {"building_detector": "v1", "damage_classifier": "v1"},
                        "mock_mode": False,
                        "inference_ms": 15,
                    },
                )
            if request.url.path == "/detect":
                if survivor_down:
                    raise httpx.ConnectError("Connection refused", request=request)
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "count": 2,
                        "detections": [
                            {"bbox": [60.0, 60.0, 80.0, 90.0], "confidence": 0.85},
                            {"bbox": [90.0, 60.0, 110.0, 90.0], "confidence": 0.80},
                        ],
                        "model_version": "s1",
                        "mock_mode": False,
                        "inference_ms": 12,
                    },
                )
            if request.url.path == "/health":
                if "8002" in str(request.url) and survivor_down:
                    raise httpx.ConnectError("down", request=request)
                return httpx.Response(
                    200,
                    json={"status": "ok", "service": "mock", "model_loaded": True, "mock_mode": False, "versions": {}},
                )
            return httpx.Response(404)

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    db_url = f"sqlite:///{(tmp_path / 'gw.db').as_posix()}"
    uploads = tmp_path / "uploads"

    # Full success with EXIF GPS
    app_ok = create_app(database_url=db_url, upload_dir=uploads, http_client=_build_client(False))
    with TestClient(app_ok) as client:
        resp = client.post(
            "/api/analyze",
            files={"file": ("scene_exif.jpg", _make_jpeg_with_exif(), "image/jpeg")},
        )
        assert resp.status_code == 200
        payload = resp.json()
        parsed = AnalyzeResponse.model_validate(payload)
        assert parsed.gps.source == "exif"
        assert parsed.priority.score == 7
        assert parsed.priority.level == "HIGH"

        # Check DB list, detail, annotated image endpoints
        list_resp = client.get("/api/results")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1

        det_resp = client.get(f"/api/results/{parsed.id}")
        assert det_resp.status_code == 200
        assert json.loads(det_resp.text)["id"] == parsed.id

        ann_resp = client.get(f"/api/results/{parsed.id}/annotated")
        assert ann_resp.status_code == 200
        assert ann_resp.headers["content-type"] == "image/jpeg"

    # Partial failure when survivor-service is down
    app_partial = create_app(database_url=db_url, upload_dir=uploads, http_client=_build_client(True))
    with TestClient(app_partial) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["services"]["survivor_service"]["status"] == "unavailable"

        resp2 = client.post(
            "/api/analyze",
            files={"file": ("scene_plain.jpg", _make_plain_jpeg(), "image/jpeg")},
            data={"lat": "12.34", "lon": "56.78"},
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["damage"]["status"] == "ok"
        assert data2["survivors"]["status"] == "unavailable"
        assert "error" in data2["survivors"]
        assert data2["gps"]["source"] == "manual"
        assert data2["priority"]["score"] == 5
