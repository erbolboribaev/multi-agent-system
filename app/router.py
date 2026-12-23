"""Structured request router turning user text into a gated Decision."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from app.gate import evaluate_gate
from app.llm import LLMClient, LLMError
from app.schemas import Decision, GateResult, LLMResponse, RouteResult

SYSTEM_PROMPT = """You are a request classification router for a local personal orchestrator.
The user request may be in Uzbek (UZ), Russian (RU), English (EN), or mixed languages.

Classify the request and return ONLY a single valid JSON object (no markdown fences, no extra text)
with exactly these keys:
- "task_type": one of "reply", "post", "plan", "note", "summarize", "translate", "research", "code", "email", "schedule", "question", "other"
- "urgency": one of "low", "medium", "high"
- "action": a short imperative English phrase describing what to do (max 12 words)
- "side_effect": one of:
  - "none": local/read/draft work (including drafting an email, post, or reply without sending/publishing)
  - "send": sending an email, message, or reply to someone outside the machine
  - "publish": publishing or posting content publicly
  - "delete": deleting, erasing, or permanently overwriting data
- "missing_input": boolean:
  - true: the request lacks essential facts or content needed to fulfill it without inventing details. This includes:
    - references to omitted content (e.g., "this paragraph", "this file", "that email", "указанный текст", "bu matn")
    - requests about a specific event, meeting, call, conversation, message, or topic when no facts, notes, or bullet points are provided (e.g., "write a note about today's meeting", "summarize our call", "напиши заметку о сегодняшней встрече", "bugungi uchrashuv haqida qayd yoz", "reply to Alex's email" with no email content)
  - false: the request is self-contained and provides all facts or details needed to produce a draft without inventing information (e.g., "plan a 5-day Python study schedule for a beginner", "draft a post announcing our open-source CLI tool v0.1 with caching and fallback")
  When in doubt whether key facts are missing, set "missing_input" to true.
- "confidence": object with floats between 0.0 and 1.0 for:
  - "task_type"
  - "urgency"
  - "action"
"""

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _extract_json_text(raw_text: str) -> str:
    """Strip an outer markdown code fence when an LLM adds one."""
    match = _CODE_FENCE_RE.match(raw_text)
    if match:
        return match.group(1)
    return raw_text.strip()


def _parse_decision(raw_text: str) -> Decision:
    """Parse and validate a raw LLM string into a ``Decision``."""
    data = json.loads(_extract_json_text(raw_text))
    return Decision.model_validate(data)


def _build_retry_prompt(user_text: str, error_detail: str) -> str:
    return (
        f"Original request:\n{user_text}\n\n"
        f"Your previous response was invalid ({error_detail}). "
        "Return ONLY a valid JSON object matching the exact schema."
    )


def route_request(
    text: str,
    llm: LLMClient,
    *,
    threshold: float = 0.80,
    use_cache: bool = True,
) -> RouteResult:
    """Route a user request through the LLM once (retrying once on invalid JSON)."""
    cleaned = text.strip()
    if not cleaned:
        return RouteResult(
            decision=None,
            gate=GateResult(action="escalate", reasons=["empty_request"]),
            attempts=0,
        )

    prompt = cleaned
    attempts = 0
    last_response: LLMResponse | None = None
    last_error = ""

    for attempt in range(2):
        attempts = attempt + 1
        try:
            response = llm.complete(
                prompt,
                system=SYSTEM_PROMPT,
                json_mode=True,
                use_cache=use_cache if attempt == 0 else False,
            )
        except LLMError as exc:
            return RouteResult(
                decision=None,
                gate=GateResult(action="escalate", reasons=["all_providers_failed"]),
                provider=last_response.provider if last_response else None,
                model=last_response.model if last_response else None,
                cached=last_response.cached if last_response else False,
                attempts=attempts,
                error=str(exc),
            )

        last_response = response
        try:
            decision = _parse_decision(response.text)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            last_error = str(exc).splitlines()[0][:200]
            prompt = _build_retry_prompt(cleaned, last_error)
            continue

        gate = evaluate_gate(decision, threshold)
        return RouteResult(
            decision=decision,
            gate=gate,
            provider=response.provider,
            model=response.model,
            cached=response.cached,
            attempts=attempts,
        )

    return RouteResult(
        decision=None,
        gate=GateResult(action="escalate", reasons=["invalid_json_after_retry"]),
        provider=last_response.provider if last_response else None,
        model=last_response.model if last_response else None,
        cached=last_response.cached if last_response else False,
        attempts=attempts,
        error=last_error,
    )
