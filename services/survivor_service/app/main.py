"""FastAPI entrypoint for survivor-service (:8002)."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Request, UploadFile

from app.config import settings
from app.inference import SurvivorPipeline, validate_and_load_image
from disaster_shared import (
    HealthResponse,
    SurvivorDetectResponse,
    VersionResponse,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [survivor-service] %(message)s",
)
logger = logging.getLogger("survivor_service")

pipeline = SurvivorPipeline(
    weights_path=settings.survivor_detector_weights,
    config_path=settings.survivor_detector_config,
    tiled_inference=settings.tiled_inference,
    mock_mode=settings.mock_mode,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline.load()
    logger.info(
        "Started survivor-service (model_loaded=%s, mock_mode=%s, version=%s, conf=%.3f, tiled=%s)",
        pipeline.model_loaded,
        pipeline.mock_mode,
        pipeline.model_version,
        pipeline.conf_threshold,
        pipeline.tiled_inference,
    )
    yield


app = FastAPI(title="Survivor Detection Service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if (pipeline.model_loaded or pipeline.mock_mode) else "error",
        service="survivor-service",
        model_loaded=pipeline.model_loaded,
        mock_mode=pipeline.mock_mode,
        versions={"survivor_detector": pipeline.model_version},
    )


@app.get("/version", response_model=VersionResponse)
def version() -> VersionResponse:
    return VersionResponse(
        service="survivor-service",
        model_name=pipeline.model_info.model_name,
        checkpoint_hash=pipeline.model_info.checkpoint_hash,
        training_date=pipeline.model_info.training_date,
        class_names=pipeline.class_names,
        models={"survivor_detector": pipeline.model_info},
    )


@app.post("/detect", response_model=SurvivorDetectResponse)
async def detect(file: Annotated[UploadFile, File(...)]) -> SurvivorDetectResponse:
    raw = await file.read()
    img = validate_and_load_image(
        raw,
        max_bytes=settings.max_upload_bytes,
        max_side=settings.max_image_side,
    )
    return pipeline.detect(img)
