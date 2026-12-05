"""Configuration for gateway service."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(REPO_ROOT / ".env"), extra="ignore")

    mock_mode: bool = False
    log_level: str = "INFO"
    damage_service_url: str = "http://127.0.0.1:8001"
    survivor_service_url: str = "http://127.0.0.1:8002"
    http_timeout_seconds: float = 30.0
    http_max_retries: int = 2
    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'gateway.db').as_posix()}"
    upload_dir: Path = REPO_ROOT / "data" / "uploads"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080"
    cors_origin_regex: str | None = None
    max_upload_bytes: int = 25 * 1024 * 1024
    max_image_side: int = 8000

    # Optional Groq Situation Briefing settings (OFF by default)
    briefing_enabled: bool = False
    groq_api_key: str = ""
    groq_model: str = ""
    briefing_timeout_s: float = 5.0
    briefing_send_location: bool = False

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
