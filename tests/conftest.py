"""Shared pytest fixtures and fake LLM client (tests never call real APIs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.schemas import LLMResponse


@dataclass
class RecordedCall:
    """Record of a single invocation of ``FakeLLMClient.complete``."""

    prompt: str
    system: str | None
    json_mode: bool
    use_cache: bool


class FakeLLMClient:
    """Deterministic fake LLM client returning scripted responses or errors."""

    def __init__(
        self,
        outcomes: list[LLMResponse | str | Exception] | None = None,
        daily_usage: list[dict[str, Any]] | None = None,
    ) -> None:
        self._outcomes = list(outcomes or [])
        self._daily_usage = list(daily_usage or [])
        self.calls: list[RecordedCall] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = True,
        use_cache: bool = True,
    ) -> LLMResponse:
        self.calls.append(
            RecordedCall(
                prompt=prompt,
                system=system,
                json_mode=json_mode,
                use_cache=use_cache,
            )
        )
        if not self._outcomes:
            raise AssertionError("FakeLLMClient ran out of scripted outcomes")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, LLMResponse):
            return outcome
        return LLMResponse(
            text=outcome,
            provider="fake",
            model="fake-model",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
            cached=False,
            latency_ms=1.0,
        )

    def get_daily_usage(self, day: str | None = None) -> list[dict[str, Any]]:
        if day is None:
            return list(self._daily_usage)
        return [row for row in self._daily_usage if row.get("day") == day]


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Return isolated settings that do not read the repository .env file."""
    return Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        gemini_api_key="test-gemini-key",
        groq_model="openai/gpt-oss-20b",
        gemini_model="gemini-3.5-flash-lite",
        confidence_threshold=0.80,
        llm_db_path=tmp_path / "llm_state.db",
        max_retry_after_seconds=10.0,
    )
