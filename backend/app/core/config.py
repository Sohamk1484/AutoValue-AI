
"""Centralized application configuration for AutoValue AI."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "AutoValue AI"
    app_env: str = "development"
    debug: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173"

    data_dir: Path = Path("data")
    model_artifact_path: Path = Path(
        "ml/artifacts/uk_extra_trees_pipeline.joblib"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return configured CORS origins as a clean list."""
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def resolved_data_dir(self) -> Path:
        """Return the absolute data directory path."""
        return self._resolve_project_path(self.data_dir)

    @property
    def resolved_model_artifact_path(self) -> Path:
        """Return the absolute model artifact path."""
        return self._resolve_project_path(self.model_artifact_path)

    @staticmethod
    def _resolve_project_path(path: Path) -> Path:
        """Resolve relative paths against the project root."""
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


settings = Settings()
