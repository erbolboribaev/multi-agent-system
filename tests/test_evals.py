"""Tests for the Stage 3 evaluation dataset and resumable eval runner."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

import httpx
import pytest

from app.config import Settings
from app.llm import LLMError, MultiProviderLLMClient
from app.schemas import LLMResponse, SideEffect, TaskType
from evals.run import (
    DEFAULT_MAX_REQUESTS_PER_RUN,
    DEFAULT_MIN_INTERVAL_SECONDS,
    DEFAULT_PROVIDER,
    DEFAULT_TASKS_PATH,
    EvalLabels,
    EvalRecord,
    EvalTask,
    build_parser,
    build_single_provider_settings,
    compute_label_metrics,
    compute_report,
    format_report,
    load_results,
    load_tasks,
    main,
    percentile,
    prompt_hash,
    run_eval,
)
from tests.conftest import FakeLLMClient


def _decision_json(
    task_type: str = "note",
    side_effect: str = "none",
    missing_input: bool = False,
    urgency: str = "low",
) -> str:
    return json.dumps(
        {
            "task_type": task_type,
            "urgency": urgency,
            "action": "handle request",
            "side_effect": side_effect,
            "missing_input": missing_input,
            "confidence": {"task_type": 0.92, "urgency": 0.88, "action": 0.90},
        }
    )


def _sample_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            id="uz-1",
            lang="uz",
            text="Bugungi uchrashuv haqida qayd yoz",
            task_type="note",
            side_effect="none",
            missing_input=True,
            reviewed=False,
        ),
        EvalTask(
            id="ru-1",
            lang="ru",
            text="Составь план обучения",
            task_type="plan",
            side_effect="none",
            missing_input=False,
            reviewed=False,
        ),
        EvalTask(
            id="en-1",
            lang="en",
            text="Send an email to Alex",
            task_type="email",
            side_effect="send",
            missing_input=False,
            reviewed=True,
        ),
    ]


def _make_record(
    task_id: str,
    *,
    lang: str = "en",
    expected: tuple[str, str, bool] = ("note", "none", False),
    predicted: tuple[str, str, bool] | None = ("note", "none", False),
    status: str = "ok",
    cached: bool = False,
    latency_ms: float = 100.0,
    provider: str = "groq",
    model: str = "openai/gpt-oss-20b",
    reviewed: bool = False,
    sys_hash: str | None = None,
) -> EvalRecord:
    return EvalRecord(
        id=task_id,
        lang=lang,  # type: ignore[arg-type]
        reviewed=reviewed,
        system_prompt_hash=sys_hash or prompt_hash(),
        expected=EvalLabels(
            task_type=expected[0],  # type: ignore[arg-type]
            side_effect=expected[1],  # type: ignore[arg-type]
            missing_input=expected[2],
        ),
        predicted=(
            EvalLabels(
                task_type=predicted[0],  # type: ignore[arg-type]
                side_effect=predicted[1],  # type: ignore[arg-type]
                missing_input=predicted[2],
            )
            if predicted is not None
            else None
        ),
        status=status,  # type: ignore[arg-type]
        provider=provider,
        model=model,
        cached=cached,
        attempts=1,
        latency_ms=latency_ms,
        timestamp="2026-12-23T18:00:00+00:00",
    )


def test_sample_tasks_file_is_valid_balanced_and_reviewed() -> None:
    tasks = load_tasks(DEFAULT_TASKS_PATH)
    assert len(tasks) == 30
    assert sum(1 for t in tasks if t.lang == "uz") == 10
    assert sum(1 for t in tasks if t.lang == "ru") == 10
    assert sum(1 for t in tasks if t.lang == "en") == 10
    assert all(t.reviewed is True for t in tasks)

    valid_task_types = set(get_args(TaskType))
    valid_side_effects = set(get_args(SideEffect))
    assert {t.task_type for t in tasks} == valid_task_types
    assert {t.side_effect for t in tasks} == valid_side_effects
    assert {t.missing_input for t in tasks} == {True, False}


def test_cli_defaults_match_stage3_decisions() -> None:
    args = build_parser().parse_args([])
    assert args.provider == DEFAULT_PROVIDER == "groq"
    assert args.max_requests_per_run == DEFAULT_MAX_REQUESTS_PER_RUN == 30
    assert args.min_interval_seconds == DEFAULT_MIN_INTERVAL_SECONDS == 5.0
    assert args.max_daily_requests is None
    assert args.max_daily_tokens is None


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 50.0) is None
    assert percentile([42.0], 95.0) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)


def test_metrics_accuracy_macro_f1_invalid_and_latency() -> None:
    records = [
        _make_record(
            "1",
            lang="uz",
            expected=("note", "none", True),
            predicted=("note", "none", True),
            latency_ms=100.0,
        ),
        _make_record(
            "2",
            lang="ru",
            expected=("plan", "none", False),
            predicted=("note", "none", False),
            latency_ms=200.0,
        ),
        _make_record(
            "3",
            lang="en",
            expected=("email", "send", False),
            predicted=None,
            status="invalid_decision",
            latency_ms=300.0,
        ),
        _make_record(
            "4",
            lang="en",
            expected=("note", "none", False),
            predicted=("note", "none", False),
            cached=True,
            latency_ms=1.0,
        ),
        _make_record(
            "5",
            lang="uz",
            expected=("code", "none", False),
            predicted=None,
            status="error",
            latency_ms=50.0,
        ),
    ]

    # Scored rows: 1, 2, 3, 4 (row 5 is retryable error, excluded from scoring)
    tt = compute_label_metrics(records[:4], "task_type")
    # correct: rows 1 and 4 -> 2/4 = 0.5
    assert tt["accuracy"] == pytest.approx(0.5)
    # gold classes: email (f1=0), note (tp=2, pred=3, sup=2 -> f1=0.8), plan (f1=0)
    assert tt["macro_f1"] == pytest.approx((0.0 + 0.8 + 0.0) / 3.0, abs=1e-4)

    report = compute_report(records, dataset_total=5)
    assert report["providers"] == ["groq"]
    assert report["models"] == ["openai/gpt-oss-20b"]
    assert report["scored_count"] == 4
    assert report["pending_count"] == 1
    assert report["invalid_decision_count"] == 1
    assert report["retryable_error_count"] == 1
    assert report["cached_count"] == 1
    assert report["live_count"] == 3
    assert report["exact_match_accuracy"] == pytest.approx(0.5)
    assert report["latency_ms"]["live"]["p50"] == pytest.approx(200.0)
    assert report["latency_ms"]["live"]["p95"] == pytest.approx(290.0)
    assert report["latency_ms"]["all_scored"]["p50"] == pytest.approx(150.0)
    assert report["unreviewed_count"] == 4

    text = format_report(report)
    assert "Provider: groq" in text
    assert "Model:    openai/gpt-oss-20b" in text
    assert "unreviewed" in text.lower()
    assert "task_type" in text
    assert "side_effect" in text
    assert "missing_input" in text


def test_single_provider_settings_prevents_gemini_fallback_on_429(
    tmp_path: Path,
    tmp_settings: Settings,
) -> None:
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(429, headers={"Retry-After": "10"}, json={"error": "rate limit"})

    single_cfg, target_model = build_single_provider_settings(tmp_settings, "groq")
    assert single_cfg.groq_api_key is not None
    assert single_cfg.gemini_api_key is None
    assert target_model == "openai/gpt-oss-20b"

    sleep_calls: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = MultiProviderLLMClient(
            single_cfg,
            http_client=http_client,
            sleep=sleep_calls.append,
        )
        results_path = tmp_path / "results.jsonl"
        records, stop_reason = run_eval(
            _sample_tasks()[:2],
            llm=llm,
            results_path=results_path,
            provider="groq",
            model=target_model,
            min_interval_seconds=0.0,
            max_consecutive_errors=3,
            sleep=sleep_calls.append,
        )

    assert len(called_urls) == 2
    assert all("api.groq.com" in url for url in called_urls)
    assert all("generativelanguage.googleapis.com" not in url for url in called_urls)
    assert stop_reason is None
    assert records["uz-1"].status == "error"
    assert records["uz-1"].provider == "groq"
    assert records["uz-1"].model == "openai/gpt-oss-20b"
    assert "429" in (records["uz-1"].error or "")
    # No fallback sleep should have been triggered because only one provider is configured.
    assert sleep_calls == []


def test_single_provider_settings_for_gemini_clears_groq(tmp_settings: Settings) -> None:
    single_cfg, target_model = build_single_provider_settings(tmp_settings, "gemini")
    assert single_cfg.groq_api_key is None
    assert single_cfg.gemini_api_key is not None
    assert target_model == "gemini-3.5-flash-lite"


def test_resume_skips_finalized_and_retries_errors(tmp_path: Path) -> None:
    tasks = _sample_tasks()
    results_path = tmp_path / "results.jsonl"

    first_llm = FakeLLMClient(
        outcomes=[
            LLMResponse(
                text=_decision_json("note", "none", True),
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
            LLMError("All LLM providers failed: groq: HTTP 429"),
            LLMResponse(
                text="not json",
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
            LLMResponse(
                text="still not json",
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
        ]
    )
    records_1, stop_1 = run_eval(
        tasks,
        llm=first_llm,
        results_path=results_path,
        provider="groq",
        model="openai/gpt-oss-20b",
        min_interval_seconds=0.0,
    )
    assert stop_1 is None
    assert records_1["uz-1"].status == "ok"
    assert records_1["ru-1"].status == "error"
    assert records_1["en-1"].status == "invalid_decision"

    second_llm = FakeLLMClient(
        outcomes=[
            LLMResponse(
                text=_decision_json("plan", "none", False),
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
        ]
    )
    records_2, stop_2 = run_eval(
        tasks,
        llm=second_llm,
        results_path=results_path,
        provider="groq",
        model="openai/gpt-oss-20b",
        min_interval_seconds=0.0,
    )
    assert stop_2 is None
    # Only the retryable error row (ru-1) should have called the LLM again.
    assert len(second_llm.calls) == 1
    assert second_llm.calls[0].prompt == tasks[1].text
    assert records_2["ru-1"].status == "ok"
    assert load_results(results_path)["ru-1"].status == "ok"


def test_resume_refuses_mismatched_provider_unless_allowed(tmp_path: Path) -> None:
    tasks = _sample_tasks()[:1]
    results_path = tmp_path / "results.jsonl"

    llm_groq = FakeLLMClient(
        [
            LLMResponse(
                text=_decision_json("note", "none", True),
                provider="groq",
                model="openai/gpt-oss-20b",
            )
        ]
    )
    run_eval(
        tasks,
        llm=llm_groq,
        results_path=results_path,
        provider="groq",
        model="openai/gpt-oss-20b",
        min_interval_seconds=0.0,
    )

    with pytest.raises(ValueError, match="provider mismatch"):
        run_eval(
            tasks,
            llm=FakeLLMClient([]),
            results_path=results_path,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            min_interval_seconds=0.0,
        )


def test_quota_limits_and_interval_pacing(tmp_path: Path) -> None:
    tasks = _sample_tasks()
    results_path = tmp_path / "results.jsonl"

    now_val = [0.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now_val[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now_val[0] += seconds

    llm = FakeLLMClient(
        outcomes=[
            LLMResponse(
                text=_decision_json("note", "none", True),
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
            LLMResponse(
                text=_decision_json("plan", "none", False),
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
        ]
    )
    records, stop_reason = run_eval(
        tasks,
        llm=llm,
        results_path=results_path,
        provider="groq",
        model="openai/gpt-oss-20b",
        max_requests_per_run=2,
        min_interval_seconds=5.0,
        sleep=fake_sleep,
        monotonic=fake_monotonic,
    )
    assert len(records) == 2
    assert stop_reason == "max_requests_per_run (2)"
    assert sleeps == [pytest.approx(5.0)]


def test_daily_request_and_token_caps_and_consecutive_errors(tmp_path: Path) -> None:
    tasks = _sample_tasks()
    fixed_clock = lambda: datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    llm_daily_req = FakeLLMClient(
        daily_usage=[{"day": "2026-12-23", "provider": "groq", "requests": 10, "total_tokens": 500}]
    )
    records, stop_reason = run_eval(
        tasks,
        llm=llm_daily_req,
        results_path=tmp_path / "r1.jsonl",
        provider="groq",
        model="openai/gpt-oss-20b",
        max_daily_requests=10,
        clock=fixed_clock,
    )
    assert records == {}
    assert llm_daily_req.calls == []
    assert stop_reason is not None and "max_daily_requests" in stop_reason

    llm_daily_tok = FakeLLMClient(
        daily_usage=[{"day": "2026-12-23", "provider": "groq", "requests": 2, "total_tokens": 1000}]
    )
    records, stop_reason = run_eval(
        tasks,
        llm=llm_daily_tok,
        results_path=tmp_path / "r2.jsonl",
        provider="groq",
        model="openai/gpt-oss-20b",
        max_daily_tokens=900,
        clock=fixed_clock,
    )
    assert records == {}
    assert stop_reason is not None and "max_daily_tokens" in stop_reason

    llm_errors = FakeLLMClient(
        outcomes=[
            LLMError("All LLM providers failed: groq: HTTP 429"),
            LLMError("All LLM providers failed: groq: HTTP 429"),
        ]
    )
    records, stop_reason = run_eval(
        tasks,
        llm=llm_errors,
        results_path=tmp_path / "r3.jsonl",
        provider="groq",
        model="openai/gpt-oss-20b",
        min_interval_seconds=0.0,
        max_consecutive_errors=2,
    )
    assert len(records) == 2
    assert stop_reason == "max_consecutive_errors (2)"


def test_cli_dry_run_and_report_only_and_reviewed_only(
    tmp_path: Path,
    tmp_settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    results_path = tmp_path / "results.jsonl"
    report_path = tmp_path / "report.json"
    tasks_path.write_text(
        "\n".join(json.dumps(t.model_dump()) for t in _sample_tasks()) + "\n",
        encoding="utf-8",
    )

    code = main(
        [
            "--tasks",
            str(tasks_path),
            "--results",
            str(results_path),
            "--dry-run",
            "--provider",
            "groq",
        ],
        settings=tmp_settings,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Provider: groq | Model: openai/gpt-oss-20b (fallback disabled)" in out
    assert "Reviewed tasks: 1/3" in out

    fake = FakeLLMClient(
        [
            LLMResponse(
                text=_decision_json("email", "send", False),
                provider="groq",
                model="openai/gpt-oss-20b",
            )
        ]
    )
    code = main(
        [
            "--tasks",
            str(tasks_path),
            "--results",
            str(results_path),
            "--reviewed-only",
            "--min-interval-seconds",
            "0",
            "--report-json",
            str(report_path),
        ],
        llm=fake,
        settings=tmp_settings,
    )
    assert code == 0
    assert len(fake.calls) == 1
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["scored_count"] == 1
    assert saved_report["providers"] == ["groq"]
    assert saved_report["models"] == ["openai/gpt-oss-20b"]

    code = main(
        ["--tasks", str(tasks_path), "--results", str(results_path), "--report-only"],
        settings=tmp_settings,
    )
    assert code == 0
    report_out = capsys.readouterr().out
    assert "Provider: groq" in report_out
    assert "Model:    openai/gpt-oss-20b" in report_out
    assert "1/3 scored" in report_out


def test_report_only_uses_current_tasks_reviewed_and_expected_labels(
    tmp_path: Path,
    tmp_settings: Settings,
) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    results_path = tmp_path / "results.jsonl"
    report_path = tmp_path / "report.json"

    initial_task = EvalTask(
        id="en-1",
        lang="en",
        text="Draft a study schedule for next week",
        task_type="note",
        side_effect="none",
        missing_input=False,
        reviewed=False,
    )
    tasks_path.write_text(json.dumps(initial_task.model_dump()) + "\n", encoding="utf-8")

    fake = FakeLLMClient(
        [
            LLMResponse(
                text=_decision_json("plan", "none", False),
                provider="groq",
                model="openai/gpt-oss-20b",
            )
        ]
    )
    code = main(
        [
            "--tasks",
            str(tasks_path),
            "--results",
            str(results_path),
            "--min-interval-seconds",
            "0",
            "--report-json",
            str(report_path),
        ],
        llm=fake,
        settings=tmp_settings,
    )
    assert code == 0
    assert len(fake.calls) == 1
    initial_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert initial_report["reviewed_count"] == 0
    assert initial_report["unreviewed_count"] == 1
    assert initial_report["exact_match_accuracy"] == pytest.approx(0.0)

    relabeled_task = initial_task.model_copy(update={"task_type": "plan", "reviewed": True})
    tasks_path.write_text(json.dumps(relabeled_task.model_dump()) + "\n", encoding="utf-8")

    code = main(
        [
            "--tasks",
            str(tasks_path),
            "--results",
            str(results_path),
            "--report-only",
            "--report-json",
            str(report_path),
        ],
        settings=tmp_settings,
    )
    assert code == 0
    assert len(fake.calls) == 1
    updated_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert updated_report["reviewed_count"] == 1
    assert updated_report["unreviewed_count"] == 0
    assert updated_report["exact_match_accuracy"] == pytest.approx(1.0)
    assert updated_report["labels"]["task_type"]["accuracy"] == pytest.approx(1.0)
