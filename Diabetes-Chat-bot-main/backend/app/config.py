"""Application settings, loaded from environment / .env (never hardcode secrets)."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM parser — optional. Without a key the deterministic fallback parser is used.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-flash-lite-latest"  # alias for the cheapest current flash-lite

    # Artifact + data paths
    model_artifact_path: Path = _BACKEND_DIR / "ml" / "model_artifact" / "dr_model.pkl"

    # CORS — comma-separated origins for the frontend dev server.
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @cached_property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key)


settings = Settings()
