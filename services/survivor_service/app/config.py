"""Configuration for survivor-service."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(REPO_ROOT / ".env"), extra="ignore")

    mock_mode: bool = Field(default=False, validation_alias=AliasChoices("SURVIVOR_MOCK_MODE", "MOCK_MODE"))
    log_level: str = "INFO"
    survivor_detector_weights: Path = REPO_ROOT / "models" / "survivor_detector" / "best.pt"
    survivor_detector_config: Path = REPO_ROOT / "models" / "survivor_detector" / "config.json"
    tiled_inference: bool = False
    max_upload_bytes: int = 25 * 1024 * 1024
    max_image_side: int = 8000


settings = Settings()
