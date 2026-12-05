"""Single-source-of-truth Pydantic v2 contracts across all services."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DAMAGE_CLASSES: tuple[str, ...] = (
    "no_damage",
    "minor_damage",
    "major_damage",
    "destroyed",
)

SEVERITY_POINTS: dict[str, int] = {
    "no_damage": 0,
    "minor_damage": 2,
    "major_damage": 5,
    "destroyed": 7,
}

DamageClass = Literal["no_damage", "minor_damage", "major_damage", "destroyed"]
GpsSource = Literal["exif", "manual", "none"]
PriorityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ServiceStatus = Literal["ok", "unavailable"]
BriefingSource = Literal["groq", "template"]
BriefingFallbackReason = Literal[
    "disabled",
    "no_key",
    "timeout",
    "rate_limited",
    "auth_error",
    "network_error",
    "validation_failed",
    "empty_response",
]


class GpsInfo(BaseModel):
    lat: float | None = None
    lon: float | None = None
    source: GpsSource = "none"


class DamageCounts(BaseModel):
    no_damage: int = 0
    minor_damage: int = 0
    major_damage: int = 0
    destroyed: int = 0


class BuildingDetection(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    detector_confidence: float = Field(..., ge=0.0, le=1.0)
    damage_class: DamageClass
    class_probs: dict[DamageClass, float]


class DamagePredictResponse(BaseModel):
    status: ServiceStatus = "ok"
    building_count: int = 0
    counts: DamageCounts = Field(default_factory=DamageCounts)
    worst_class: DamageClass | None = None
    buildings: list[BuildingDetection] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(default_factory=dict)
    mock_mode: bool = False
    inference_ms: int = 0


class DamageGatewaySection(BaseModel):
    status: ServiceStatus
    error: str | None = None
    building_count: int | None = None
    counts: DamageCounts | None = None
    worst_class: DamageClass | None = None
    buildings: list[BuildingDetection] | None = None


class SurvivorDetection(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)


class SurvivorDetectResponse(BaseModel):
    status: ServiceStatus = "ok"
    count: int = 0
    detections: list[SurvivorDetection] = Field(default_factory=list)
    model_version: str = "unknown"
    mock_mode: bool = False
    inference_ms: int = 0


class SurvivorGatewaySection(BaseModel):
    status: ServiceStatus
    error: str | None = None
    count: int | None = None
    detections: list[SurvivorDetection] | None = None


class PriorityInfo(BaseModel):
    score: int = Field(..., ge=0, le=10)
    level: PriorityLevel
    explanation: str


class TimingsMs(BaseModel):
    damage: int | None = None
    survivors: int | None = None
    total: int


class AnalyzeResponse(BaseModel):
    id: str
    filename: str
    created_at: str
    gps: GpsInfo
    damage: DamageGatewaySection
    survivors: SurvivorGatewaySection
    priority: PriorityInfo
    timings_ms: TimingsMs
    model_versions: dict[str, str] = Field(default_factory=dict)
    mock_mode: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    service: str
    model_loaded: bool
    mock_mode: bool
    versions: dict[str, str] = Field(default_factory=dict)


class ModelVersionInfo(BaseModel):
    model_name: str
    checkpoint_hash: str
    training_date: str
    class_names: list[str]


class VersionResponse(BaseModel):
    service: str
    model_name: str
    checkpoint_hash: str
    training_date: str
    class_names: list[str]
    models: dict[str, ModelVersionInfo] = Field(default_factory=dict)


class ServiceHealthSummary(BaseModel):
    status: ServiceStatus
    model_loaded: bool = False
    mock_mode: bool = False
    versions: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


class BriefingHealthInfo(BaseModel):
    enabled: bool = False
    key_present: bool = False
    last_status: str | None = None


class BriefingResponse(BaseModel):
    id: str
    text: str
    source: BriefingSource
    model: str | None = None
    fallback_reason: BriefingFallbackReason | None = None
    validated: bool = True
    generated_at: str


class GatewayHealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "gateway"
    mock_mode: bool = False
    services: dict[str, ServiceHealthSummary]
    briefing: BriefingHealthInfo = Field(default_factory=BriefingHealthInfo)


class ResultSummary(BaseModel):
    id: str
    filename: str
    created_at: str
    gps: GpsInfo
    building_count: int
    damage_counts: DamageCounts
    worst_class: DamageClass | None = None
    survivor_count: int
    priority: PriorityInfo
    mock_mode: bool = False


class PaginatedResultsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ResultSummary]
