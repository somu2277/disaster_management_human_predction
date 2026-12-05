"""Unit tests for optional Groq Situation Briefing feature."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.briefing.service import BriefingService
from app.briefing.template_briefing import build_briefing_payload
from app.briefing.validator import validate_briefing_text
from app.main import create_app


def _make_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(buf, format="JPEG")
    return buf.getvalue()


def _sample_analysis_dict() -> dict:
    return {
        "id": "res-1",
        "filename": "secret_drone_01.jpg",
        "created_at": "2026-12-04T10:25:00Z",
        "gps": {"lat": 15.828149, "lon": 78.037342, "source": "manual"},
        "damage": {
            "status": "ok",
            "building_count": 6,
            "counts": {
                "no_damage": 2,
                "minor_damage": 1,
                "major_damage": 2,
                "destroyed": 1,
            },
            "worst_class": "destroyed",
            "buildings": [
                {
                    "bbox": [1.0, 2.0, 10.0, 12.0],
                    "detector_confidence": 0.9,
                    "damage_class": "destroyed",
                    "class_probs": {
                        "no_damage": 0.05,
                        "minor_damage": 0.05,
                        "major_damage": 0.1,
                        "destroyed": 0.8,
                    },
                }
            ],
        },
        "survivors": {"status": "ok", "count": 2, "detections": []},
        "priority": {
            "score": 9,
            "level": "CRITICAL",
            "explanation": "Destroyed buildings present (7) + 2 survivors detected (+2)",
        },
        "timings_ms": {"damage": 20, "survivors": 15, "total": 40},
        "model_versions": {"building_detector": "v1"},
        "mock_mode": False,
    }


def test_validator_accepts_valid_and_rejects_invented_number() -> None:
    payload = build_briefing_payload(_sample_analysis_dict(), send_location=False)
    ok_text = (
        "Out of 6 assessed buildings, 1 is destroyed, 2 have major damage, "
        "1 has minor damage, and 2 have no damage. "
        "2 possible survivors were detected. Priority is 9/10 (CRITICAL)."
    )
    assert validate_briefing_text(ok_text, payload) == (True, None)

    bad_text = "14 destroyed buildings and 2 survivors detected. Priority 9/10 (CRITICAL)."
    valid, reason = validate_briefing_text(bad_text, payload)
    assert valid is False
    assert reason == "unexpected_number:14"

    too_long = "One. Two. Three. Four. Five."
    valid_len, reason_len = validate_briefing_text(too_long, payload)
    assert valid_len is False
    assert reason_len == "exceeds_max_4_sentences"

    med_claim = "2 survivors were located and are currently stable. Priority 9/10 (CRITICAL)."
    valid_med, reason_med = validate_briefing_text(med_claim, payload)
    assert valid_med is False
    assert reason_med == "disallowed_claim:stable"


def test_payload_strips_images_filenames_and_rounds_location_only_when_enabled() -> None:
    sample = _sample_analysis_dict()
    no_loc = build_briefing_payload(sample, send_location=False)
    serialized = json.dumps(no_loc)
    assert "secret_drone_01.jpg" not in serialized
    assert "approximate_location" not in no_loc
    assert "buildings" not in no_loc

    with_loc = build_briefing_payload(sample, send_location=True)
    assert with_loc["approximate_location"] == {"lat": 15.828, "lon": 78.037}


def test_predictions_identical_with_briefing_on_off_or_failing(tmp_path: Path) -> None:
    def _mock_transport(fail_groq: bool = False) -> httpx.AsyncClient:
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
                                "bbox": [1.0, 2.0, 20.0, 25.0],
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
                        "model_versions": {"building_detector": "v1"},
                        "mock_mode": False,
                        "inference_ms": 10,
                    },
                )
            if request.url.path == "/detect":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "count": 1,
                        "detections": [{"bbox": [30.0, 30.0, 40.0, 50.0], "confidence": 0.8}],
                        "model_version": "s1",
                        "mock_mode": False,
                        "inference_ms": 8,
                    },
                )
            if "api.groq.com" in str(request.url):
                if fail_groq:
                    return httpx.Response(500, json={"error": "server error"})
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "1 major damage building and 1 survivor. Priority 6/10."}}]},
                )
            return httpx.Response(200, json={"status": "ok", "model_loaded": True, "mock_mode": False, "versions": {}})

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    img_bytes = _make_jpeg()
    outputs = []
    for idx, (enabled, fail) in enumerate([(False, False), (True, False), (True, True)]):
        svc = BriefingService(
            enabled=enabled,
            api_key="test-fake-key-do-not-leak",
            model="test-model",
            timeout_s=2.0,
        )
        app = create_app(
            database_url=f"sqlite:///{(tmp_path / f'gw_{idx}.db').as_posix()}",
            upload_dir=tmp_path / f"up_{idx}",
            http_client=_mock_transport(fail_groq=fail),
            briefing_service=svc,
        )
        with TestClient(app) as client:
            r = client.post(
                "/api/analyze",
                files={"file": ("scene.jpg", img_bytes, "image/jpeg")},
                data={"lat": "15.8281", "lon": "78.0373"},
            )
            assert r.status_code == 200
            data = r.json()
            for stable_key in ("gps", "damage", "survivors", "priority", "model_versions", "mock_mode"):
                outputs.append((idx, stable_key, data[stable_key]))

    base = {k: v for i, k, v in outputs if i == 0}
    for i in (1, 2):
        cur = {k: v for j, k, v in outputs if j == i}
        assert cur == base


@pytest.mark.asyncio
async def test_groq_fallbacks_privacy_cache_and_secret_hygiene(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    fake_secret = "fake_test_token_VALUE999999"
    sample = _sample_analysis_dict()

    # 1. no_key -> template fallback
    svc_no_key = BriefingService(enabled=True, api_key="", model="m1")
    async with httpx.AsyncClient() as cl:
        res_nk = await svc_no_key.get_briefing("id1", sample, cl)
    assert res_nk.source == "template"
    assert res_nk.fallback_reason == "no_key"

    # 2. HTTP 401 -> auth_error with ZERO retries and NO secret logged
    calls_401 = 0

    def h401(req: httpx.Request) -> httpx.Response:
        nonlocal calls_401
        calls_401 += 1
        return httpx.Response(401, json={"error": "invalid"})

    svc_401 = BriefingService(enabled=True, api_key=fake_secret, model="m1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(h401)) as cl:
        res_401 = await svc_401.get_briefing("id1", sample, cl)
    assert calls_401 == 1
    assert res_401.source == "template"
    assert res_401.fallback_reason == "auth_error"

    # 3. HTTP 429, 500, timeout -> retries once then template fallback
    for status_code, expected_reason in [(429, "rate_limited"), (500, "network_error")]:
        calls = 0

        def h_err(req: httpx.Request, code=status_code) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(code, headers={"retry-after": "0.1"})

        svc_e = BriefingService(enabled=True, api_key=fake_secret, model="m1")
        async with httpx.AsyncClient(transport=httpx.MockTransport(h_err)) as cl:
            res_e = await svc_e.get_briefing("id1", sample, cl)
        assert calls == 2
        assert res_e.source == "template"
        assert res_e.fallback_reason == expected_reason

    def h_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    svc_to = BriefingService(enabled=True, api_key=fake_secret, model="m1", timeout_s=0.5)
    async with httpx.AsyncClient(transport=httpx.MockTransport(h_timeout)) as cl:
        res_to = await svc_to.get_briefing("id1", sample, cl)
    assert res_to.source == "template"
    assert res_to.fallback_reason == "timeout"

    # 4. Success + captured request privacy check + cache check (second call makes 0 HTTP calls)
    captured_bodies: list[dict] = []

    def h_ok(req: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "1 destroyed and 2 major-damage buildings among 6 total; 2 survivors detected. Priority 9/10."
                        }
                    }
                ]
            },
        )

    svc_ok = BriefingService(enabled=True, api_key=fake_secret, model="m1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(h_ok)) as cl:
        r1 = await svc_ok.get_briefing("id1", sample, cl, include_location=False)
        r2 = await svc_ok.get_briefing("id1", sample, cl, include_location=False)
    assert r1.source == "groq"
    assert r1.fallback_reason is None
    assert r2.text == r1.text
    assert len(captured_bodies) == 1  # cached!
    user_payload = json.loads(captured_bodies[0]["messages"][1]["content"])
    assert "secret_drone_01.jpg" not in json.dumps(user_payload)
    assert "approximate_location" not in user_payload

    # 5. Assert secret NEVER appears in logs
    assert fake_secret not in caplog.text

    # 6. Include location = True rounds to 3 decimals in payload sent to Groq
    loc_bodies: list[dict] = []

    def h_loc(req: httpx.Request) -> httpx.Response:
        loc_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "1 destroyed building and 2 survivors near 15.828, 78.037. Priority 9/10."
                        }
                    }
                ]
            },
        )

    svc_loc = BriefingService(enabled=True, api_key=fake_secret, model="m1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(h_loc)) as cl:
        res_loc = await svc_loc.get_briefing("id1", sample, cl, include_location=True)
    assert res_loc.source == "groq"
    sent_loc_payload = json.loads(loc_bodies[0]["messages"][1]["content"])
    assert sent_loc_payload["approximate_location"] == {"lat": 15.828, "lon": 78.037}
    assert fake_secret not in caplog.text


@pytest.mark.asyncio
async def test_validator_rejection_triggers_template_fallback_and_endpoint_contract(
    tmp_path: Path,
) -> None:
    sample = _sample_analysis_dict()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/predict":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "building_count": 1,
                    "counts": {"no_damage": 0, "minor_damage": 0, "major_damage": 1, "destroyed": 0},
                    "worst_class": "major_damage",
                    "buildings": [
                        {
                            "bbox": [1.0, 2.0, 10.0, 12.0],
                            "detector_confidence": 0.9,
                            "damage_class": "major_damage",
                            "class_probs": {"no_damage": 0.0, "minor_damage": 0.0, "major_damage": 1.0, "destroyed": 0.0},
                        }
                    ],
                    "model_versions": {"building_detector": "v1"},
                    "mock_mode": False,
                    "inference_ms": 5,
                },
            )
        if req.url.path == "/detect":
            return httpx.Response(
                200,
                json={"status": "ok", "count": 1, "detections": [], "model_version": "s1", "mock_mode": False, "inference_ms": 5},
            )
        if "api.groq.com" in str(req.url):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "999 destroyed buildings reported immediately."}}]},
            )
        return httpx.Response(200, json={"status": "ok", "model_loaded": True, "mock_mode": False, "versions": {}})

    svc = BriefingService(enabled=True, api_key="fake_test_token_KEY", model="m1")
    app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'ep.db').as_posix()}",
        upload_dir=tmp_path / "uploads",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        briefing_service=svc,
    )
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["briefing"] == {"enabled": True, "key_present": True, "last_status": None}

        an = client.post("/api/analyze", files={"file": ("a.jpg", _make_jpeg(), "image/jpeg")}).json()
        br = client.get(f"/api/results/{an['id']}/briefing")
        assert br.status_code == 200
        bjson = br.json()
        assert bjson["source"] == "template"
        assert bjson["fallback_reason"] == "validation_failed"
        assert bjson["validated"] is True
        assert "major-damage" in bjson["text"]

    # Also keep unused sample reference clean
    assert sample["id"] == "res-1"
