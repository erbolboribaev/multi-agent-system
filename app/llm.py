"""Multi-provider LLM client with SQLite cache, fallback, and daily usage tracking."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from app.config import Settings
from app.schemas import LLMResponse

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(RuntimeError):
    """Raised when no LLM provider is available or all providers fail."""


class LLMClient(Protocol):
    """Interface implemented by real and fake LLM clients."""

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = True,
        use_cache: bool = True,
    ) -> LLMResponse: ...

    def get_daily_usage(self, day: str | None = None) -> list[dict[str, Any]]: ...


def make_cache_key(model: str, prompt: str, system: str | None = None) -> str:
    """Compute a deterministic SHA-256 cache key from model, system, and prompt."""
    payload = f"{model}\0{system or ''}\0{prompt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_retry_after(
    header_value: str | None,
    *,
    now: Callable[[], datetime] | None = None,
    max_seconds: float = 10.0,
) -> float:
    """Parse an HTTP ``Retry-After`` header (seconds or HTTP-date), capped."""
    if not header_value or max_seconds <= 0:
        return 0.0
    raw = header_value.strip()
    if not raw:
        return 0.0

    seconds: float | None = None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            target = parsedate_to_datetime(raw)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            current = now() if now is not None else datetime.now(timezone.utc)
            seconds = (target - current).total_seconds()
        except (TypeError, ValueError):
            return 0.0

    if seconds <= 0:
        return 0.0
    return min(seconds, max_seconds)


class SQLiteLLMState:
    """SQLite-backed cache and daily provider usage counter."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_usage (
                    day TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    requests INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, provider)
                )
                """
            )

    def get_cached(self, cache_key: str) -> LLMResponse | None:
        """Return a cached response if present."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT provider, model, response_text, prompt_tokens,
                       completion_tokens, total_tokens
                FROM llm_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return LLMResponse(
            text=row["response_text"],
            provider=row["provider"],
            model=row["model"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            cached=True,
            latency_ms=0.0,
        )

    def set_cached(
        self,
        cache_key: str,
        response: LLMResponse,
        *,
        created_at: str,
    ) -> None:
        """Insert or replace a cached response entry."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_cache (
                    cache_key, provider, model, response_text,
                    prompt_tokens, completion_tokens, total_tokens, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    provider = excluded.provider,
                    model = excluded.model,
                    response_text = excluded.response_text,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    total_tokens = excluded.total_tokens,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    response.provider,
                    response.model,
                    response.text,
                    response.prompt_tokens,
                    response.completion_tokens,
                    response.total_tokens,
                    created_at,
                ),
            )

    def record_usage(
        self,
        *,
        day: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
    ) -> None:
        """Increment daily request and token counters for ``provider``."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_usage (
                    day, provider, requests, prompt_tokens,
                    completion_tokens, total_tokens
                )
                VALUES (?, ?, 1, ?, ?, ?)
                ON CONFLICT(day, provider) DO UPDATE SET
                    requests = daily_usage.requests + 1,
                    prompt_tokens = daily_usage.prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = daily_usage.completion_tokens + excluded.completion_tokens,
                    total_tokens = daily_usage.total_tokens + excluded.total_tokens
                """,
                (day, provider, prompt_tokens, completion_tokens, total_tokens),
            )

    def get_daily_usage(self, day: str | None = None) -> list[dict[str, Any]]:
        """Fetch daily usage rows ordered by day descending and provider name."""
        with self._connect() as conn:
            if day is None:
                rows = conn.execute(
                    """
                    SELECT day, provider, requests, prompt_tokens,
                           completion_tokens, total_tokens
                    FROM daily_usage
                    ORDER BY day DESC, provider ASC
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT day, provider, requests, prompt_tokens,
                           completion_tokens, total_tokens
                    FROM daily_usage
                    WHERE day = ?
                    ORDER BY provider ASC
                    """,
                    (day,),
                ).fetchall()
        return [dict(row) for row in rows]


class _RetryableProviderError(Exception):
    """Internal error signaling HTTP 429 or 5xx with optional wait duration."""

    def __init__(self, message: str, retry_after: float = 0.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class MultiProviderLLMClient:
    """Calls Groq first and falls back to Gemini on rate limits or server errors."""

    def __init__(
        self,
        settings: Settings,
        *,
        state: SQLiteLLMState | None = None,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.state = state or SQLiteLLMState(settings.llm_db_path)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=settings.llm_timeout_seconds)
        self._sleep = sleep
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> MultiProviderLLMClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _configured_providers(self) -> list[tuple[str, str, str]]:
        providers: list[tuple[str, str, str]] = []
        groq_key = self.settings.get_api_key("groq")
        if groq_key:
            providers.append(("groq", self.settings.groq_model, groq_key))
        gemini_key = self.settings.get_api_key("gemini")
        if gemini_key:
            providers.append(("gemini", self.settings.gemini_model, gemini_key))
        return providers

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = True,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Send a completion request with caching, fallback, and usage tracking."""
        providers = self._configured_providers()
        if not providers:
            raise LLMError("No LLM API keys configured (set GROQ_API_KEY or GEMINI_API_KEY).")

        if use_cache:
            for _, model, _ in providers:
                cached = self.state.get_cached(make_cache_key(model, prompt, system))
                if cached is not None:
                    return cached

        errors: list[str] = []
        for idx, (provider, model, api_key) in enumerate(providers):
            try:
                response = self._call_provider(
                    provider=provider,
                    model=model,
                    api_key=api_key,
                    prompt=prompt,
                    system=system,
                    json_mode=json_mode,
                )
            except _RetryableProviderError as exc:
                errors.append(f"{provider}: {exc}")
                has_fallback = idx + 1 < len(providers)
                if has_fallback and exc.retry_after > 0:
                    self._sleep(exc.retry_after)
                continue
            except LLMError as exc:
                errors.append(f"{provider}: {exc}")
                continue

            now = self._clock()
            self.state.record_usage(
                day=now.astimezone(timezone.utc).date().isoformat(),
                provider=provider,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
            )
            if use_cache:
                self.state.set_cached(
                    make_cache_key(model, prompt, system),
                    response,
                    created_at=now.astimezone(timezone.utc).isoformat(),
                )
            return response

        raise LLMError("All LLM providers failed: " + "; ".join(errors))

    def get_daily_usage(self, day: str | None = None) -> list[dict[str, Any]]:
        """Return daily request and token counts per provider."""
        return self.state.get_daily_usage(day)

    def _call_provider(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        prompt: str,
        system: str | None,
        json_mode: bool,
    ) -> LLMResponse:
        if provider == "groq":
            return self._call_groq(model, api_key, prompt, system, json_mode)
        if provider == "gemini":
            return self._call_gemini(model, api_key, prompt, system, json_mode)
        raise LLMError(f"Unsupported provider: {provider}")

    def _handle_http_error(self, provider: str, response: httpx.Response) -> None:
        status = response.status_code
        if status == 429 or 500 <= status <= 599:
            retry_after = parse_retry_after(
                response.headers.get("Retry-After"),
                now=self._clock,
                max_seconds=self.settings.max_retry_after_seconds,
            )
            raise _RetryableProviderError(
                f"HTTP {status}",
                retry_after=retry_after,
            )
        if status >= 400:
            raise LLMError(f"{provider} HTTP {status}")

    def _call_groq(
        self,
        model: str,
        api_key: str,
        prompt: str,
        system: str | None,
        json_mode: bool,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        try:
            response = self._client.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise _RetryableProviderError(f"network error: {type(exc).__name__}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        self._handle_http_error("groq", response)
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            total_tokens = int(
                usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"groq returned malformed response: {exc}") from exc

        if not isinstance(text, str):
            raise LLMError("groq returned non-text message content")

        return LLMResponse(
            text=text,
            provider="groq",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached=False,
            latency_ms=latency_ms,
        )

    def _call_gemini(
        self,
        model: str,
        api_key: str,
        prompt: str,
        system: str | None,
        json_mode: bool,
    ) -> LLMResponse:
        url = f"{GEMINI_API_BASE}/{model}:generateContent"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        started = time.perf_counter()
        try:
            response = self._client.post(
                url,
                headers={"x-goog-api-key": api_key},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise _RetryableProviderError(f"network error: {type(exc).__name__}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        self._handle_http_error("gemini", response)
        try:
            data = response.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
            usage = data.get("usageMetadata") or {}
            prompt_tokens = int(usage.get("promptTokenCount", 0) or 0)
            completion_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
            total_tokens = int(
                usage.get("totalTokenCount", prompt_tokens + completion_tokens) or 0
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"gemini returned malformed response: {exc}") from exc

        if not text:
            raise LLMError("gemini returned empty message content")

        return LLMResponse(
            text=text,
            provider="gemini",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached=False,
            latency_ms=latency_ms,
        )
