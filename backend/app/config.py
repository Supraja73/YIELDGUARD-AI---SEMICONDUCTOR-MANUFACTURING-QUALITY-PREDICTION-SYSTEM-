"""Environment-based configuration. Nothing secret has a default; see .env.example."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = Field("development", alias="YG_ENV")
    database_url: str | None = Field(None, alias="DATABASE_URL")
    artifact_dir: Path = Field(BACKEND_DIR / "artifacts", alias="YG_ARTIFACT_DIR")
    cors_origins: str = Field("http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS")
    max_upload_bytes: int = Field(25 * 1024 * 1024, alias="MAX_UPLOAD_BYTES")
    max_upload_rows: int = Field(50_000, alias="MAX_UPLOAD_ROWS")
    max_upload_columns: int = Field(2_000, alias="MAX_UPLOAD_COLUMNS")
    log_level: str = Field("INFO", alias="LOG_LEVEL")
    log_json: bool = Field(True, alias="LOG_JSON")
    service_name: str = "yieldguard-api"
    version: str = "1.0.0"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
