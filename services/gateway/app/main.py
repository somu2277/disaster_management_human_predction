"""FastAPI entrypoint for Disaster Response Gateway (:8000)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

from app.annotate import draw_annotations
from app.briefing import BriefingService
from app.config import settings
from app.db import build_session_factory, get_record, list_results, save_analysis
from app.gps import resolve_gps
from app.priority import compute_priority
from disaster_shared import (
    AnalyzeResponse,
    BriefingResponse,
    DamageGatewaySection,
    DamagePredictResponse,
    GatewayHealthResponse,
    ImageValidationError,
    PaginatedResultsResponse,
    ServiceHealthSummary,
    SurvivorDetectResponse,
    SurvivorGatewaySection,
    TimingsMs,
    validate_and_open_image,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [gateway] %(message)s",
)
logger = logging.getLogger("gateway")


def create_app(
    database_url: str | None = None,
    upload_dir: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
    briefing_service: BriefingService | None = None,
) -> FastAPI:
    """Create configured gateway FastAPI app (supports test injection)."""
    db_url = database_url or settings.database_url
    uploads = Path(upload_dir or settings.upload_dir)
    session_factory = build_session_factory(db_url)
    briefing = briefing_service or BriefingService(
        enabled=settings.briefing_enabled,
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        timeout_s=settings.briefing_timeout_s,
        default_send_location=settings.briefing_send_location,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        uploads.mkdir(parents=True, exist_ok=True)
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.http_timeout_seconds)
        )
        app_instance.state.http_client = client
        app_instance.state.session_factory = session_factory
        app_instance.state.upload_dir = uploads
        app_instance.state.briefing_service = briefing
        yield
        if owns_client:
            await client.aclose()

    app = FastAPI(title="Disaster Response Gateway", version="1.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    async def _post_with_retries(
        client: httpx.AsyncClient,
        url: str,
        filename: str,
        raw_bytes: bytes,
        content_type: str,
        request_id: str,
    ) -> tuple[dict[str, Any] | None, str | None, int]:
        t0 = time.perf_counter()
        last_err = "Unknown error"
        max_attempts = 1 + max(0, settings.http_max_retries)
        for attempt in range(1, max_attempts + 1):
            try:
                resp = await client.post(
                    url,
                    files={"file": (filename, raw_bytes, content_type)},
                    headers={"X-Request-ID": request_id},
                )
                if resp.status_code >= 500:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                elif resp.status_code >= 400:
                    elapsed = int(round((time.perf_counter() - t0) * 1000))
                    return None, f"HTTP {resp.status_code}: {resp.text[:200]}", elapsed
                else:
                    elapsed = int(round((time.perf_counter() - t0) * 1000))
                    return resp.json(), None, elapsed
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                await asyncio.sleep(0.25 * attempt)

        elapsed = int(round((time.perf_counter() - t0) * 1000))
        return None, last_err, elapsed

    async def _fetch_downstream_health(
        client: httpx.AsyncClient,
        base_url: str,
    ) -> ServiceHealthSummary:
        try:
            resp = await client.get(f"{base_url.rstrip('/')}/health", timeout=5.0)
            if resp.status_code != 200:
                return ServiceHealthSummary(
                    status="unavailable",
                    error=f"HTTP {resp.status_code}",
                )
            data = resp.json()
            return ServiceHealthSummary(
                status="ok",
                model_loaded=bool(data.get("model_loaded", False)),
                mock_mode=bool(data.get("mock_mode", False)),
                versions=dict(data.get("versions", {})),
            )
        except Exception as exc:  # noqa: BLE001
            return ServiceHealthSummary(status="unavailable", error=str(exc))

    @app.get("/api/health", response_model=GatewayHealthResponse)
    async def api_health(request: Request) -> GatewayHealthResponse:
        client: httpx.AsyncClient = request.app.state.http_client
        dmg_health, surv_health = await asyncio.gather(
            _fetch_downstream_health(client, settings.damage_service_url),
            _fetch_downstream_health(client, settings.survivor_service_url),
        )
        all_ok = dmg_health.status == "ok" and surv_health.status == "ok"
        any_mock = settings.mock_mode or dmg_health.mock_mode or surv_health.mock_mode
        return GatewayHealthResponse(
            status="ok" if all_ok else "degraded",
            service="gateway",
            mock_mode=any_mock,
            services={
                "damage_service": dmg_health,
                "survivor_service": surv_health,
            },
            briefing=request.app.state.briefing_service.health_info(),
        )

    @app.post("/api/analyze")
    async def analyze(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        lat: Annotated[float | None, Form()] = None,
        lon: Annotated[float | None, Form()] = None,
    ) -> JSONResponse:
        t_total_start = time.perf_counter()
        raw_bytes = await file.read()
        filename = Path(file.filename or "upload.jpg").name

        try:
            pil_img, img_fmt = validate_and_open_image(
                raw_bytes,
                max_bytes=settings.max_upload_bytes,
                max_side=settings.max_image_side,
            )
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        try:
            gps = resolve_gps(raw_bytes, manual_lat=lat, manual_lon=lon)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        client: httpx.AsyncClient = request.app.state.http_client
        content_type = "image/png" if img_fmt == "PNG" else "image/jpeg"

        damage_task = _post_with_retries(
            client,
            f"{settings.damage_service_url.rstrip('/')}/predict",
            filename,
            raw_bytes,
            content_type,
            req_id,
        )
        survivor_task = _post_with_retries(
            client,
            f"{settings.survivor_service_url.rstrip('/')}/detect",
            filename,
            raw_bytes,
            content_type,
            req_id,
        )
        (dmg_json, dmg_err, dmg_ms), (surv_json, surv_err, surv_ms) = await asyncio.gather(
            damage_task, survivor_task
        )

        model_versions: dict[str, str] = {}
        any_mock = settings.mock_mode

        if dmg_json is not None:
            parsed_dmg = DamagePredictResponse.model_validate(dmg_json)
            damage_section = DamageGatewaySection(
                status="ok",
                building_count=parsed_dmg.building_count,
                counts=parsed_dmg.counts,
                worst_class=parsed_dmg.worst_class,
                buildings=parsed_dmg.buildings,
            )
            model_versions.update(parsed_dmg.model_versions)
            any_mock = any_mock or parsed_dmg.mock_mode
        else:
            damage_section = DamageGatewaySection(
                status="unavailable",
                error=dmg_err or "damage-service unavailable",
            )

        if surv_json is not None:
            parsed_surv = SurvivorDetectResponse.model_validate(surv_json)
            survivors_section = SurvivorGatewaySection(
                status="ok",
                count=parsed_surv.count,
                detections=parsed_surv.detections,
            )
            model_versions["survivor_detector"] = parsed_surv.model_version
            any_mock = any_mock or parsed_surv.mock_mode
        else:
            survivors_section = SurvivorGatewaySection(
                status="unavailable",
                error=surv_err or "survivor-service unavailable",
            )

        priority = compute_priority(damage_section, survivors_section)
        result_id = str(uuid.uuid4())
        created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        ext = ".png" if img_fmt == "PNG" else ".jpg"
        upload_root: Path = request.app.state.upload_dir
        orig_path = upload_root / f"{result_id}_orig{ext}"
        ann_path = upload_root / f"{result_id}_annotated.jpg"
        orig_path.write_bytes(raw_bytes)
        draw_annotations(pil_img, damage_section, survivors_section, ann_path)

        total_ms = int(round((time.perf_counter() - t_total_start) * 1000))
        response_obj = AnalyzeResponse(
            id=result_id,
            filename=filename,
            created_at=created_at,
            gps=gps,
            damage=damage_section,
            survivors=survivors_section,
            priority=priority,
            timings_ms=TimingsMs(damage=dmg_ms, survivors=surv_ms, total=total_ms),
            model_versions=model_versions,
            mock_mode=any_mock,
        )

        with request.app.state.session_factory() as session:
            save_analysis(session, response_obj, orig_path, ann_path)

        logger.info(
            "Analyzed id=%s file=%s priority=%s(%d) gps=%s total_ms=%d",
            result_id,
            filename,
            priority.level,
            priority.score,
            gps.source,
            total_ms,
        )
        return JSONResponse(content=response_obj.model_dump(exclude_none=True))

    @app.get("/api/results", response_model=PaginatedResultsResponse)
    def get_results(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> PaginatedResultsResponse:
        with request.app.state.session_factory() as session:
            total, items = list_results(session, limit=limit, offset=offset)
        return PaginatedResultsResponse(total=total, limit=limit, offset=offset, items=items)

    @app.get("/api/results/{result_id}")
    def get_result_detail(request: Request, result_id: str) -> JSONResponse:
        with request.app.state.session_factory() as session:
            rec = get_record(session, result_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Result '{result_id}' not found.")
            return JSONResponse(content=json.loads(rec.full_json))

    @app.get("/api/results/{result_id}/annotated")
    def get_annotated_image(request: Request, result_id: str) -> FileResponse:
        session: Session
        with request.app.state.session_factory() as session:
            rec = get_record(session, result_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Result '{result_id}' not found.")
            ann_path = Path(rec.annotated_path)
            if not ann_path.is_file():
                raise HTTPException(status_code=404, detail="Annotated image file missing on disk.")
            return FileResponse(path=str(ann_path), media_type="image/jpeg")

    @app.get("/api/results/{result_id}/briefing", response_model=BriefingResponse)
    async def get_result_briefing(
        request: Request,
        result_id: str,
        include_location: Annotated[bool | None, Query()] = None,
    ) -> BriefingResponse:
        with request.app.state.session_factory() as session:
            rec = get_record(session, result_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Result '{result_id}' not found.")
            analysis_json = json.loads(rec.full_json)

        svc: BriefingService = request.app.state.briefing_service
        client: httpx.AsyncClient = request.app.state.http_client
        return await svc.get_briefing(
            result_id=result_id,
            analysis_json=analysis_json,
            http_client=client,
            include_location=include_location,
        )

    @app.get("/")
    def root_index() -> dict[str, str]:
        """Lightweight root probe for PaaS / Docker readiness checks (HF Spaces, Render)."""
        return {
            "status": "ok",
            "service": "gateway",
            "health": "/api/health",
            "docs": "/docs",
        }

    return app


app = create_app()
