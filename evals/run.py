"""Resumable Stage 3 evaluation runner for the structured request router.

Examples:
    python -m evals.run --dry-run
    python -m evals.run --provider groq --max-requests-per-run 30 --min-interval-seconds 5
    python -m evals.run --report-only --results evals/results.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.config import Settings, load_settings
from app.llm import LLMClient, MultiProviderLLMClient, make_cache_key
from app.router import SYSTEM_PROMPT, route_request
from app.schemas import SideEffect, TaskType, Urgency

EvalLang = Literal["uz", "ru", "en"]
EvalProvider = Literal["groq", "gemini"]
EvalStatus = Literal["ok", "invalid_decision", "error"]
LABEL_NAMES: tuple[str, ...] = ("task_type", "side_effect", "missing_input")

DEFAULT_TASKS_PATH = Path("evals/tasks.jsonl")
DEFAULT_RESULTS_PATH = Path("evals/results.jsonl")
DEFAULT_PROVIDER: EvalProvider = "groq"
DEFAULT_MAX_REQUESTS_PER_RUN = 30
DEFAULT_MIN_INTERVAL_SECONDS = 5.0
DEFAULT_MAX_CONSECUTIVE_ERRORS = 3


class EvalTask(BaseModel):
    """One labeled evaluation request stored in ``evals/tasks.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    lang: EvalLang
    text: str = Field(min_length=1, max_length=10_000)
    task_type: TaskType
    side_effect: SideEffect
    missing_input: bool
    reviewed: bool = False
    notes: str | None = None

    @field_validator("id", "text")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value must not be empty or whitespace")
        return stripped


class EvalLabels(BaseModel):
    """Gold or predicted label tuple evaluated by Stage 3."""

    model_config = ConfigDict(extra="forbid")

    task_type: TaskType
    side_effect: SideEffect
    missing_input: bool


class EvalRecord(BaseModel):
    """One persisted evaluation outcome line in the resumable results JSONL."""

    model_config = ConfigDict(extra="forbid")

    id: str
    lang: EvalLang
    reviewed: bool
    system_prompt_hash: str
    expected: EvalLabels
    predicted: EvalLabels | None = None
    predicted_urgency: Urgency | None = None
    predicted_confidence: dict[str, float] | None = None
    gate_action: Literal["execute", "escalate"] | None = None
    gate_reasons: list[str] = Field(default_factory=list)
    status: EvalStatus
    provider: str
    model: str
    cached: bool = False
    attempts: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    timestamp: str
    error: str | None = None


def prompt_hash(system_prompt: str = SYSTEM_PROMPT) -> str:
    """Return a short deterministic SHA-256 digest for the router system prompt."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]


def build_single_provider_settings(
    settings: Settings,
    provider: EvalProvider,
) -> tuple[Settings, str]:
    """Return a copy of ``settings`` restricted strictly to ``provider`` and its model.

    Clearing the other provider's API key guarantees ``MultiProviderLLMClient``
    never falls back across providers during an eval run.
    """
    if provider == "groq":
        return settings.model_copy(update={"gemini_api_key": None}), settings.groq_model
    if provider == "gemini":
        return settings.model_copy(update={"groq_api_key": None}), settings.gemini_model
    raise ValueError(f"Unsupported provider: {provider!r}")


def load_tasks(path: Path, *, reviewed_only: bool = False) -> list[EvalTask]:
    """Load and validate JSONL evaluation tasks, enforcing unique IDs."""
    if not path.exists():
        raise FileNotFoundError(f"Tasks file not found: {path}")

    tasks: list[EvalTask] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                task = EvalTask.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid task at {path}:{line_no}: {exc}") from exc
            if task.id in seen_ids:
                raise ValueError(f"Duplicate task id {task.id!r} at {path}:{line_no}")
            seen_ids.add(task.id)
            if reviewed_only and not task.reviewed:
                continue
            tasks.append(task)
    return tasks


def load_results(path: Path) -> dict[str, EvalRecord]:
    """Load results JSONL keeping the latest record per task ID."""
    if not path.exists():
        return {}

    records: dict[str, EvalRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                record = EvalRecord.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid result at {path}:{line_no}: {exc}") from exc
            records[record.id] = record
    return records


def append_result(path: Path, record: EvalRecord) -> None:
    """Append one record to JSONL and flush immediately for crash-safe resumption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.model_dump(), ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def check_resume_compatibility(
    existing: dict[str, EvalRecord],
    *,
    provider: str,
    model: str,
    system_prompt_hash: str,
) -> list[str]:
    """Return mismatch descriptions if finalized rows differ from current run config."""
    mismatches: list[str] = []
    finalized = [rec for rec in existing.values() if rec.status in ("ok", "invalid_decision")]
    if not finalized:
        return mismatches

    existing_providers = sorted({rec.provider for rec in finalized})
    existing_models = sorted({rec.model for rec in finalized})
    existing_hashes = sorted({rec.system_prompt_hash for rec in finalized})

    if any(p != provider for p in existing_providers):
        mismatches.append(f"provider mismatch (existing={existing_providers}, current={provider})")
    if any(m != model for m in existing_models):
        mismatches.append(f"model mismatch (existing={existing_models}, current={model})")
    if any(h != system_prompt_hash for h in existing_hashes):
        mismatches.append(
            f"system_prompt_hash mismatch (existing={existing_hashes}, current={system_prompt_hash})"
        )
    return mismatches


def percentile(values: Sequence[float], q: float) -> float | None:
    """Compute the ``q``-th percentile (0..100) using linear interpolation."""
    if not values:
        return None
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q must be between 0 and 100, got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def _label_key(value: str | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def compute_label_metrics(
    records: Sequence[EvalRecord],
    label_name: str,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1 (gold-present classes), and per-class stats."""
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "correct": 0,
            "accuracy": None,
            "macro_f1": None,
            "per_class": {},
        }

    correct = 0
    gold_counts: dict[str, int] = {}
    pred_counts: dict[str, int] = {}
    tp_counts: dict[str, int] = {}

    for rec in records:
        gold = _label_key(getattr(rec.expected, label_name))
        gold_counts[gold] = gold_counts.get(gold, 0) + 1
        if rec.predicted is None:
            continue
        pred = _label_key(getattr(rec.predicted, label_name))
        pred_counts[pred] = pred_counts.get(pred, 0) + 1
        if pred == gold:
            correct += 1
            tp_counts[gold] = tp_counts.get(gold, 0) + 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for cls in sorted(gold_counts):
        support = gold_counts[cls]
        tp = tp_counts.get(cls, 0)
        predicted_n = pred_counts.get(cls, 0)
        precision = tp / predicted_n if predicted_n > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_values.append(f1)
        per_class[cls] = {
            "support": support,
            "predicted": predicted_n,
            "tp": tp,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else None
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "macro_f1": round(macro_f1, 4) if macro_f1 is not None else None,
        "per_class": per_class,
    }


def compute_report(
    records: Sequence[EvalRecord],
    *,
    dataset_total: int | None = None,
    stop_reason: str | None = None,
    target_provider: str | None = None,
    target_model: str | None = None,
) -> dict[str, Any]:
    """Compute a complete Stage 3 summary report from evaluation records."""
    scored = [rec for rec in records if rec.status in ("ok", "invalid_decision")]
    retryable_errors = [rec for rec in records if rec.status == "error"]
    invalid_decisions = [rec for rec in scored if rec.status == "invalid_decision"]
    cached_rows = [rec for rec in scored if rec.cached]
    live_rows = [rec for rec in scored if not rec.cached]

    providers = sorted({rec.provider for rec in scored}) if scored else (
        [target_provider] if target_provider else []
    )
    models = sorted({rec.model for rec in scored}) if scored else (
        [target_model] if target_model else []
    )
    prompt_hashes = sorted({rec.system_prompt_hash for rec in scored})

    label_metrics = {name: compute_label_metrics(scored, name) for name in LABEL_NAMES}
    exact_matches = sum(
        1
        for rec in scored
        if rec.predicted is not None
        and rec.predicted.task_type == rec.expected.task_type
        and rec.predicted.side_effect == rec.expected.side_effect
        and rec.predicted.missing_input == rec.expected.missing_input
    )

    by_language: dict[str, dict[str, Any]] = {}
    for lang in ("uz", "ru", "en"):
        lang_rows = [rec for rec in scored if rec.lang == lang]
        if not lang_rows:
            continue
        lang_exact = sum(
            1
            for rec in lang_rows
            if rec.predicted is not None
            and rec.predicted.task_type == rec.expected.task_type
            and rec.predicted.side_effect == rec.expected.side_effect
            and rec.predicted.missing_input == rec.expected.missing_input
        )
        by_language[lang] = {
            "total": len(lang_rows),
            "exact_match_accuracy": round(lang_exact / len(lang_rows), 4),
            "task_type_accuracy": compute_label_metrics(lang_rows, "task_type")["accuracy"],
            "side_effect_accuracy": compute_label_metrics(lang_rows, "side_effect")["accuracy"],
            "missing_input_accuracy": compute_label_metrics(lang_rows, "missing_input")["accuracy"],
        }

    all_latencies = [rec.latency_ms for rec in scored]
    live_latencies = [rec.latency_ms for rec in live_rows]
    reviewed_count = sum(1 for rec in scored if rec.reviewed)

    total_expected = dataset_total if dataset_total is not None else len(records)
    pending_count = max(0, total_expected - len(scored))

    return {
        "providers": providers,
        "models": models,
        "mixed_provider_or_model": len(providers) > 1 or len(models) > 1,
        "system_prompt_hashes": prompt_hashes,
        "dataset_total": total_expected,
        "scored_count": len(scored),
        "pending_count": pending_count,
        "reviewed_count": reviewed_count,
        "unreviewed_count": len(scored) - reviewed_count,
        "invalid_decision_count": len(invalid_decisions),
        "invalid_decision_rate": (
            round(len(invalid_decisions) / len(scored), 4) if scored else None
        ),
        "retryable_error_count": len(retryable_errors),
        "cached_count": len(cached_rows),
        "live_count": len(live_rows),
        "exact_match_accuracy": round(exact_matches / len(scored), 4) if scored else None,
        "labels": label_metrics,
        "latency_ms": {
            "live": {
                "count": len(live_latencies),
                "p50": _round_opt(percentile(live_latencies, 50.0)),
                "p95": _round_opt(percentile(live_latencies, 95.0)),
            },
            "all_scored": {
                "count": len(all_latencies),
                "p50": _round_opt(percentile(all_latencies, 50.0)),
                "p95": _round_opt(percentile(all_latencies, 95.0)),
            },
        },
        "by_language": by_language,
        "stop_reason": stop_reason,
    }


def _round_opt(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None else None


def select_records_for_tasks(
    records: dict[str, EvalRecord],
    tasks: Sequence[EvalTask],
) -> list[EvalRecord]:
    """Return records matching ``tasks``, overlaid with current ``reviewed`` and ``expected`` labels."""
    selected: list[EvalRecord] = []
    for task in tasks:
        rec = records.get(task.id)
        if rec is None:
            continue
        selected.append(
            rec.model_copy(
                update={
                    "reviewed": task.reviewed,
                    "expected": EvalLabels(
                        task_type=task.task_type,
                        side_effect=task.side_effect,
                        missing_input=task.missing_input,
                    ),
                }
            )
        )
    return selected


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "-"


def _fmt_ms(value: float | None) -> str:
    return f"{value:.1f} ms" if value is not None else "-"


def format_report(report: dict[str, Any]) -> str:
    """Format a report dict as a readable console summary."""
    providers = ", ".join(report["providers"]) or "-"
    models = ", ".join(report["models"]) or "-"
    lines = [
        "=== Stage 3 Evaluation Report ===",
        f"Provider: {providers}",
        f"Model:    {models}",
    ]
    if report["mixed_provider_or_model"]:
        lines.append("WARNING: Results contain mixed providers or models.")
    if report["system_prompt_hashes"]:
        lines.append(f"Prompt hash: {', '.join(report['system_prompt_hashes'])}")

    lines.append(
        f"Progress: {report['scored_count']}/{report['dataset_total']} scored | "
        f"{report['pending_count']} pending | "
        f"{report['retryable_error_count']} retryable errors | "
        f"{report['invalid_decision_count']} invalid decisions"
    )
    lines.append(
        f"Reviewed: {report['reviewed_count']}/{report['scored_count']} scored tasks"
    )
    if report["unreviewed_count"] > 0:
        lines.append(
            f"WARNING: {report['unreviewed_count']} scored task(s) are marked unreviewed; "
            "treat metrics as smoke-test numbers only."
        )
    if report["stop_reason"]:
        lines.append(f"Stopped early: {report['stop_reason']}")

    if report["scored_count"] == 0:
        lines.append("No scored results yet.")
        return "\n".join(lines)

    lines.append("")
    lines.append("Label metrics (invalid decisions counted as incorrect):")
    lines.append("  label          accuracy  macro-F1  correct/total")
    for label_name in LABEL_NAMES:
        stats = report["labels"][label_name]
        lines.append(
            f"  {label_name:14s} {_fmt_pct(stats['accuracy']):>8s}  "
            f"{_fmt_pct(stats['macro_f1']):>8s}  "
            f"{stats['correct']}/{stats['total']}"
        )
    lines.append(f"  exact_match    {_fmt_pct(report['exact_match_accuracy']):>8s}")

    live_lat = report["latency_ms"]["live"]
    all_lat = report["latency_ms"]["all_scored"]
    lines.append("")
    lines.append("Latency (end-to-end route_request):")
    lines.append(
        f"  live (n={live_lat['count']}):       "
        f"p50={_fmt_ms(live_lat['p50'])}  p95={_fmt_ms(live_lat['p95'])}"
    )
    lines.append(
        f"  all scored (n={all_lat['count']}, cached={report['cached_count']}): "
        f"p50={_fmt_ms(all_lat['p50'])}  p95={_fmt_ms(all_lat['p95'])}"
    )

    if report["by_language"]:
        lines.append("")
        lines.append("By language:")
        lines.append("  lang  n   task_type  side_effect  missing_input  exact")
        for lang, stats in report["by_language"].items():
            lines.append(
                f"  {lang:4s}  {stats['total']:<3d} "
                f"{_fmt_pct(stats['task_type_accuracy']):>9s}  "
                f"{_fmt_pct(stats['side_effect_accuracy']):>11s}  "
                f"{_fmt_pct(stats['missing_input_accuracy']):>13s}  "
                f"{_fmt_pct(stats['exact_match_accuracy']):>5s}"
            )

    lines.append("")
    lines.append("Per-class breakdown:")
    for label_name in LABEL_NAMES:
        per_class = report["labels"][label_name]["per_class"]
        lines.append(f"  [{label_name}]")
        for cls, stats in per_class.items():
            lines.append(
                f"    {cls:12s} support={stats['support']:<3d} "
                f"pred={stats['predicted']:<3d} f1={_fmt_pct(stats['f1'])}"
            )

    return "\n".join(lines)


def _get_provider_usage_today(
    llm: LLMClient,
    provider: str,
    *,
    clock: Callable[[], datetime],
) -> tuple[int, int]:
    today = clock().astimezone(timezone.utc).date().isoformat()
    requests = 0
    tokens = 0
    for row in llm.get_daily_usage(today):
        if row.get("provider") == provider:
            requests += int(row.get("requests", 0) or 0)
            tokens += int(row.get("total_tokens", 0) or 0)
    return requests, tokens


def _is_prompt_cached(
    llm: LLMClient,
    *,
    model: str,
    prompt: str,
    use_cache: bool,
) -> bool:
    if not use_cache:
        return False
    state = getattr(llm, "state", None)
    get_cached = getattr(state, "get_cached", None)
    if not callable(get_cached):
        return False
    key = make_cache_key(model, prompt, SYSTEM_PROMPT)
    return get_cached(key) is not None


def run_eval(
    tasks: Sequence[EvalTask],
    *,
    llm: LLMClient,
    results_path: Path,
    provider: EvalProvider,
    model: str,
    threshold: float = 0.80,
    use_cache: bool = True,
    max_requests_per_run: int = DEFAULT_MAX_REQUESTS_PER_RUN,
    min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
    max_daily_requests: int | None = None,
    max_daily_tokens: int | None = None,
    max_consecutive_errors: int = DEFAULT_MAX_CONSECUTIVE_ERRORS,
    reset: bool = False,
    allow_mixed: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    clock: Callable[[], datetime] | None = None,
) -> tuple[dict[str, EvalRecord], str | None]:
    """Execute pending evaluation tasks with strict single-provider quota limits."""
    now_fn = clock or (lambda: datetime.now(timezone.utc))
    sys_hash = prompt_hash(SYSTEM_PROMPT)

    if reset and results_path.exists():
        results_path.unlink()

    records = {} if reset else load_results(results_path)
    if not allow_mixed:
        mismatches = check_resume_compatibility(
            records,
            provider=provider,
            model=model,
            system_prompt_hash=sys_hash,
        )
        if mismatches:
            raise ValueError(
                "Existing results do not match this run: "
                + "; ".join(mismatches)
                + ". Use a new --results path, --reset, or --allow-mixed."
            )

    live_requests_used = 0
    consecutive_errors = 0
    last_live_call_at: float | None = None
    stop_reason: str | None = None

    for task in tasks:
        existing = records.get(task.id)
        if existing is not None and existing.status in ("ok", "invalid_decision"):
            continue

        cached_hit = _is_prompt_cached(
            llm,
            model=model,
            prompt=task.text,
            use_cache=use_cache,
        )

        if not cached_hit:
            if live_requests_used >= max_requests_per_run:
                stop_reason = f"max_requests_per_run ({max_requests_per_run})"
                break

            daily_reqs, daily_toks = _get_provider_usage_today(
                llm,
                provider,
                clock=now_fn,
            )
            if max_daily_requests is not None and daily_reqs >= max_daily_requests:
                stop_reason = f"max_daily_requests ({daily_reqs}/{max_daily_requests} for {provider})"
                break
            if max_daily_tokens is not None and daily_toks >= max_daily_tokens:
                stop_reason = f"max_daily_tokens ({daily_toks}/{max_daily_tokens} for {provider})"
                break

            if last_live_call_at is not None and min_interval_seconds > 0:
                elapsed = monotonic() - last_live_call_at
                wait = min_interval_seconds - elapsed
                if wait > 0:
                    sleep(wait)

        started = monotonic()
        route_result = route_request(
            task.text,
            llm,
            threshold=threshold,
            use_cache=use_cache,
        )
        latency_ms = max(0.0, (monotonic() - started) * 1000.0)

        if not route_result.cached:
            live_requests_used += max(1, route_result.attempts)
            last_live_call_at = monotonic()

        if route_result.decision is not None:
            decision = route_result.decision
            status: EvalStatus = "ok"
            predicted: EvalLabels | None = EvalLabels(
                task_type=decision.task_type,
                side_effect=decision.side_effect,
                missing_input=decision.missing_input,
            )
            predicted_urgency: Urgency | None = decision.urgency
            predicted_confidence: dict[str, float] | None = decision.confidence.model_dump()
            consecutive_errors = 0
        elif "all_providers_failed" in route_result.gate.reasons:
            status = "error"
            predicted = None
            predicted_urgency = None
            predicted_confidence = None
            consecutive_errors += 1
        else:
            status = "invalid_decision"
            predicted = None
            predicted_urgency = None
            predicted_confidence = None
            consecutive_errors = 0

        record = EvalRecord(
            id=task.id,
            lang=task.lang,
            reviewed=task.reviewed,
            system_prompt_hash=sys_hash,
            expected=EvalLabels(
                task_type=task.task_type,
                side_effect=task.side_effect,
                missing_input=task.missing_input,
            ),
            predicted=predicted,
            predicted_urgency=predicted_urgency,
            predicted_confidence=predicted_confidence,
            gate_action=route_result.gate.action,
            gate_reasons=list(route_result.gate.reasons),
            status=status,
            provider=route_result.provider or provider,
            model=route_result.model or model,
            cached=route_result.cached,
            attempts=route_result.attempts,
            latency_ms=round(latency_ms, 2),
            timestamp=now_fn().astimezone(timezone.utc).isoformat(),
            error=route_result.error,
        )
        append_result(results_path, record)
        records[task.id] = record

        if status == "error" and consecutive_errors >= max_consecutive_errors:
            stop_reason = f"max_consecutive_errors ({consecutive_errors})"
            break

    return records, stop_reason


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python -m evals.run``."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="Run resumable Stage 3 router evaluations with a single provider.",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument(
        "--provider",
        choices=("groq", "gemini"),
        default=DEFAULT_PROVIDER,
        help="Single provider to use (no fallback during evals).",
    )
    parser.add_argument("--reviewed-only", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--max-requests-per-run",
        type=int,
        default=DEFAULT_MAX_REQUESTS_PER_RUN,
        help="Maximum uncached API attempts allowed in this invocation.",
    )
    parser.add_argument(
        "--min-interval-seconds",
        type=float,
        default=DEFAULT_MIN_INTERVAL_SECONDS,
        help="Minimum wait between uncached live API calls.",
    )
    parser.add_argument("--max-daily-requests", type=int, default=None)
    parser.add_argument("--max-daily-tokens", type=int, default=None)
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_ERRORS,
    )
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--allow-mixed", action="store_true")
    return parser


def _write_report_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(
    argv: Sequence[str] | None = None,
    *,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> int:
    """CLI entry point for running or reporting Stage 3 evaluations."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_requests_per_run < 0:
        parser.error("--max-requests-per-run must be >= 0")
    if args.min_interval_seconds < 0:
        parser.error("--min-interval-seconds must be >= 0")
    if args.max_consecutive_errors < 1:
        parser.error("--max-consecutive-errors must be >= 1")
    if args.max_daily_requests is not None and args.max_daily_requests < 0:
        parser.error("--max-daily-requests must be >= 0")
    if args.max_daily_tokens is not None and args.max_daily_tokens < 0:
        parser.error("--max-daily-tokens must be >= 0")

    base_settings = settings or load_settings()
    single_settings, target_model = build_single_provider_settings(base_settings, args.provider)
    tasks = load_tasks(args.tasks, reviewed_only=args.reviewed_only)

    if args.report_only:
        all_records = load_results(args.results)
        selected = select_records_for_tasks(all_records, tasks)
        report = compute_report(
            selected,
            dataset_total=len(tasks),
            target_provider=args.provider,
            target_model=target_model,
        )
        print(format_report(report))
        if args.report_json is not None:
            _write_report_json(args.report_json, report)
        return 0

    if args.dry_run:
        existing = {} if args.reset else load_results(args.results)
        lang_counts = {
            lang: sum(1 for t in tasks if t.lang == lang) for lang in ("uz", "ru", "en")
        }
        reviewed_in_tasks = sum(1 for t in tasks if t.reviewed)
        done = sum(
            1
            for t in tasks
            if t.id in existing and existing[t.id].status in ("ok", "invalid_decision")
        )
        retryable = sum(
            1 for t in tasks if t.id in existing and existing[t.id].status == "error"
        )
        pending = len(tasks) - done
        print("=== Stage 3 Eval Dry Run ===")
        print(f"Tasks file: {args.tasks} ({len(tasks)} tasks: {lang_counts})")
        print(f"Reviewed tasks: {reviewed_in_tasks}/{len(tasks)}")
        print(f"Results file: {args.results} ({done} finalized, {retryable} retryable, {pending} pending)")
        print(f"Provider: {args.provider} | Model: {target_model} (fallback disabled)")
        print(
            f"Limits: max_requests_per_run={args.max_requests_per_run}, "
            f"min_interval_seconds={args.min_interval_seconds}, "
            f"max_daily_requests={args.max_daily_requests}, "
            f"max_daily_tokens={args.max_daily_tokens}"
        )
        return 0

    owns_client = llm is None
    if llm is None and not single_settings.get_api_key(args.provider):
        key_name = "GROQ_API_KEY" if args.provider == "groq" else "GEMINI_API_KEY"
        print(
            f"Error: {key_name} is not configured for --provider {args.provider}.",
            file=sys.stderr,
        )
        return 2

    client: LLMClient = llm if llm is not None else MultiProviderLLMClient(single_settings)
    try:
        records, stop_reason = run_eval(
            tasks,
            llm=client,
            results_path=args.results,
            provider=args.provider,
            model=target_model,
            threshold=single_settings.confidence_threshold,
            use_cache=not args.no_cache,
            max_requests_per_run=args.max_requests_per_run,
            min_interval_seconds=args.min_interval_seconds,
            max_daily_requests=args.max_daily_requests,
            max_daily_tokens=args.max_daily_tokens,
            max_consecutive_errors=args.max_consecutive_errors,
            reset=args.reset,
            allow_mixed=args.allow_mixed,
        )
    finally:
        if owns_client and isinstance(client, MultiProviderLLMClient):
            client.close()

    selected = select_records_for_tasks(records, tasks)
    report = compute_report(
        selected,
        dataset_total=len(tasks),
        stop_reason=stop_reason,
        target_provider=args.provider,
        target_model=target_model,
    )
    print(format_report(report))
    if args.report_json is not None:
        _write_report_json(args.report_json, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
