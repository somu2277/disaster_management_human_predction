"""Configuration for damage-service."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(REPO_ROOT / ".env"), extra="ignore")

    mock_mode: bool = Field(default=False, validation_alias=AliasChoices("DAMAGE_MOCK_MODE", "MOCK_MODE"))
    log_level: str = "INFO"
    building_detector_weights: Path = REPO_ROOT / "models" / "building_detector" / "best.pt"
    damage_classifier_weights: Path = REPO_ROOT / "models" / "damage_classifier" / "best.pt"
    damage_class_names_path: Path = REPO_ROOT / "models" / "damage_classifier" / "class_names.json"
    building_conf_threshold: float = 0.25
    building_crop_padding: float = 0.15
    max_upload_bytes: int = 25 * 1024 * 1024
    max_image_side: int = 8000


settings = Settings()
