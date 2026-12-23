"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for the orchestrator.

    API keys are stored as ``SecretStr`` so they are never printed in reprs or
    tracebacks.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-20b"
    gemini_model: str = "gemini-3.5-flash-lite"
    vault_path: Path | None = None
    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    llm_db_path: Path = Path("data/llm_state.db")
    events_db_path: Path = Path("data/events.db")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retry_after_seconds: float = Field(default=10.0, ge=0.0)

    def resolved_vault_path(self) -> Path:
        """Return the configured vault directory, defaulting to ``./vault``."""
        return self.vault_path if self.vault_path is not None else Path("vault")

    @field_validator("vault_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("groq_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def get_api_key(self, provider: str) -> str | None:
        """Return the plain API key for ``provider`` if configured."""
        secret = self.groq_api_key if provider == "groq" else self.gemini_api_key
        if secret is None:
            return None
        value = secret.get_secret_value().strip()
        return value or None


def load_settings() -> Settings:
    """Load settings from the environment and local ``.env`` file."""
    return Settings()
