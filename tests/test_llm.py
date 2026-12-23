"""Tests for the multi-provider LLM client using httpx.MockTransport."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.llm import LLMError, MultiProviderLLMClient, make_cache_key, parse_retry_after


def _groq_ok(text: str = '{"ok": true}', prompt: int = 12, completion: int = 8) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


def _gemini_ok(
    text: str = '{"ok": true}', prompt: int = 15, completion: int = 10
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "candidatesTokenCount": completion,
                "totalTokenCount": prompt + completion,
            },
        },
    )


def test_cache_key_changes_with_model_and_prompt() -> None:
    k1 = make_cache_key("model-a", "hello", "sys")
    k2 = make_cache_key("model-b", "hello", "sys")
    k3 = make_cache_key("model-a", "world", "sys")
    k4 = make_cache_key("model-a", "hello", "other")
    assert len({k1, k2, k3, k4}) == 4


def test_parse_retry_after_numeric_http_date_and_cap() -> None:
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_retry_after("3", max_seconds=10.0) == 3.0
    assert parse_retry_after("99", max_seconds=10.0) == 10.0
    assert parse_retry_after("invalid", max_seconds=10.0) == 0.0
    future = datetime(2026, 12, 23, 12, 0, 7, tzinfo=timezone.utc)
    assert parse_retry_after(format_datetime(future, usegmt=True), now=lambda: now) == 7.0
    far_future = datetime(2026, 12, 23, 12, 5, 0, tzinfo=timezone.utc)
    assert parse_retry_after(format_datetime(far_future, usegmt=True), now=lambda: now) == 10.0


def test_cache_hit_and_bypass_and_daily_usage(tmp_settings: Settings) -> None:
    calls: list[str] = []
    now = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return _groq_ok('{"task_type":"note"}', prompt=10, completion=5)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = MultiProviderLLMClient(
            tmp_settings, http_client=http, clock=lambda: now, sleep=lambda _: None
        )
        first = client.complete("save note", system="sys")
        second = client.complete("save note", system="sys")
        third = client.complete("save note", system="sys", use_cache=False)

    assert len(calls) == 2
    assert first.cached is False
    assert second.cached is True
    assert second.text == first.text
    assert third.cached is False

    usage = client.get_daily_usage("2026-12-23")
    assert usage == [
        {
            "day": "2026-12-23",
            "provider": "groq",
            "requests": 2,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        }
    ]


def test_fallback_on_429_respects_capped_retry_after(tmp_settings: Settings) -> None:
    slept: list[float] = []
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(429, headers={"Retry-After": "45"})
        assert request.headers.get("x-goog-api-key") == "test-gemini-key"
        return _gemini_ok('{"from":"gemini"}', prompt=20, completion=10)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = MultiProviderLLMClient(
            tmp_settings,
            http_client=http,
            sleep=slept.append,
            clock=lambda: datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
        )
        result = client.complete("hello")

    assert hosts == ["api.groq.com", "generativelanguage.googleapis.com"]
    assert slept == [10.0]
    assert result.provider == "gemini"
    assert result.text == '{"from":"gemini"}'
    usage = client.get_daily_usage("2026-12-23")
    assert usage[0]["provider"] == "gemini"
    assert usage[0]["requests"] == 1
    assert usage[0]["total_tokens"] == 30


def test_fallback_on_5xx_and_no_endless_retries(tmp_settings: Settings) -> None:
    hosts: list[str] = []
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(503, headers={"Retry-After": "2"})
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = MultiProviderLLMClient(
            tmp_settings,
            http_client=http,
            sleep=slept.append,
        )
        with pytest.raises(LLMError, match="All LLM providers failed"):
            client.complete("hello")

    assert hosts == ["api.groq.com", "generativelanguage.googleapis.com"]
    assert slept == [2.0]
    assert client.get_daily_usage() == []


def test_no_configured_providers_raises(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key=None,
        gemini_api_key=None,
        llm_db_path=tmp_path / "empty.db",
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as http:
        client = MultiProviderLLMClient(settings, http_client=http)
        with pytest.raises(LLMError, match="No LLM API keys configured"):
            client.complete("hello")
