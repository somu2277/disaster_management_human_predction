"""FastAPI entrypoint for damage-service (:8001)."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Request, UploadFile

from app.config import settings
from app.inference import DamagePipeline, validate_and_load_image
from disaster_shared import (
    DamagePredictResponse,
    HealthResponse,
    VersionResponse,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [damage-service] %(message)s",
)
logger = logging.getLogger("damage_service")

pipeline = DamagePipeline(
    detector_weights=settings.building_detector_weights,
    classifier_weights=settings.damage_classifier_weights,
    class_names_path=settings.damage_class_names_path,
    conf_threshold=settings.building_conf_threshold,
    crop_padding=settings.building_crop_padding,
    mock_mode=settings.mock_mode,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline.load()
    logger.info(
        "Started damage-service (model_loaded=%s, mock_mode=%s, versions=%s)",
        pipeline.model_loaded,
        pipeline.mock_mode,
        pipeline.versions,
    )
    yield


app = FastAPI(title="Building Damage Service", version="1.0.0", lifespan=lifespan)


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
        service="damage-service",
        model_loaded=pipeline.model_loaded,
        mock_mode=pipeline.mock_mode,
        versions=pipeline.versions,
    )


@app.get("/version", response_model=VersionResponse)
def version() -> VersionResponse:
    cls_info = pipeline.model_infos.get("damage_classifier")
    return VersionResponse(
        service="damage-service",
        model_name=cls_info.model_name if cls_info else "unknown",
        checkpoint_hash=cls_info.checkpoint_hash if cls_info else "unknown",
        training_date=cls_info.training_date if cls_info else "unknown",
        class_names=pipeline.class_names,
        models=pipeline.model_infos,
    )


@app.post("/predict", response_model=DamagePredictResponse)
async def predict(file: Annotated[UploadFile, File(...)]) -> DamagePredictResponse:
    raw = await file.read()
    img = validate_and_load_image(
        raw,
        max_bytes=settings.max_upload_bytes,
        max_side=settings.max_image_side,
    )
    return pipeline.predict(img)
