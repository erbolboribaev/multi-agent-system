"""Command-line entry point for Stage 1 request routing."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from app.config import Settings, load_settings
from app.llm import LLMClient, MultiProviderLLMClient
from app.router import route_request
from app.schemas import RouteResult


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m app.cli``."""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Classify a user request and evaluate the execution gate.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="User request text (Uzbek, Russian, or English).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output only the structured RouteResult JSON.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the SQLite response cache for the first attempt.",
    )
    parser.add_argument(
        "--usage",
        action="store_true",
        help="Show daily request and token counts per provider and exit.",
    )
    return parser


def _format_human(result: RouteResult) -> str:
    lines: list[str] = []
    if result.decision is not None:
        d = result.decision
        lines.append(f"Decision: {json.dumps(d.model_dump(), ensure_ascii=False)}")
    else:
        lines.append("Decision: None")

    reasons = f" ({', '.join(result.gate.reasons)})" if result.gate.reasons else ""
    lines.append(f"Gate: {result.gate.action}{reasons}")

    meta = (
        f"Provider: {result.provider or '-'} | Model: {result.model or '-'} | "
        f"Cached: {result.cached} | Attempts: {result.attempts}"
    )
    lines.append(meta)
    if result.error:
        lines.append(f"Error: {result.error}")
    return "\n".join(lines)


def _format_usage(rows: list[dict[str, object]], *, as_json: bool) -> str:
    if as_json:
        return json.dumps(rows, ensure_ascii=False, indent=2)
    if not rows:
        return "No API usage recorded yet."
    lines = ["day        provider  requests  prompt_tok  completion_tok  total_tok"]
    for row in rows:
        lines.append(
            f"{str(row['day']):10s} "
            f"{str(row['provider']):8s}  "
            f"{int(row['requests']):8d}  "
            f"{int(row['prompt_tokens']):10d}  "
            f"{int(row['completion_tokens']):14d}  "
            f"{int(row['total_tokens']):9d}"
        )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> int:
    """Run the Stage 1 CLI and return a process exit code."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = settings or load_settings()

    if not args.usage and not args.text:
        parser.error("Provide request text or pass --usage.")

    owns_client = llm is None
    client: LLMClient = llm if llm is not None else MultiProviderLLMClient(cfg)
    try:
        if args.usage:
            print(_format_usage(client.get_daily_usage(), as_json=args.json))
            return 0

        result = route_request(
            args.text,
            client,
            threshold=cfg.confidence_threshold,
            use_cache=not args.no_cache,
        )
        if args.json:
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        else:
            print(_format_human(result))
        return 0
    finally:
        if owns_client and isinstance(client, MultiProviderLLMClient):
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
