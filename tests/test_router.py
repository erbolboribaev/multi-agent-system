"""Tests for the structured request router."""

from __future__ import annotations

import json

import pytest

from app.llm import LLMError
from app.router import SYSTEM_PROMPT, route_request
from tests.conftest import FakeLLMClient


def _decision_json(**overrides: object) -> str:
    payload: dict[str, object] = {
        "task_type": "note",
        "urgency": "low",
        "action": "save meeting notes",
        "side_effect": "none",
        "missing_input": False,
        "confidence": {"task_type": 0.95, "urgency": 0.90, "action": 0.92},
    }
    payload.update(overrides)
    return json.dumps(payload)


@pytest.mark.parametrize(
    ("text", "task_type", "side_effect", "expected_gate"),
    [
        ("Bugungi uchrashuv haqida qayd yoz", "note", "none", "execute"),
        ("Составь план обучения на неделю", "plan", "none", "execute"),
        ("Send the invoice email to Alex", "email", "send", "escalate"),
    ],
)
def test_route_multilingual_valid_decisions(
    text: str,
    task_type: str,
    side_effect: str,
    expected_gate: str,
) -> None:
    fake = FakeLLMClient([_decision_json(task_type=task_type, side_effect=side_effect)])
    result = route_request(text, fake, threshold=0.80)
    assert result.attempts == 1
    assert result.decision is not None
    assert result.decision.task_type == task_type
    assert result.decision.side_effect == side_effect
    assert result.gate.action == expected_gate
    assert fake.calls[0].json_mode is True


def test_route_escalates_when_missing_input_is_true() -> None:
    fake = FakeLLMClient([_decision_json(task_type="translate", missing_input=True)])
    result = route_request("Переведи этот абзац на английский язык", fake, threshold=0.80)
    assert result.attempts == 1
    assert result.decision is not None
    assert result.decision.missing_input is True
    assert result.gate.action == "escalate"
    assert result.gate.reasons == ["missing_input"]


@pytest.mark.parametrize(
    "text",
    [
        "write a note about today's meeting",
        "напиши заметку о сегодняшней встрече",
        "Bugungi uchrashuv haqida qayd yoz",
    ],
)
def test_route_escalates_meeting_note_without_details(text: str) -> None:
    fake = FakeLLMClient([_decision_json(task_type="note", side_effect="none", missing_input=True)])
    result = route_request(text, fake, threshold=0.80)
    assert result.attempts == 1
    assert result.decision is not None
    assert result.decision.missing_input is True
    assert result.gate.action == "escalate"
    assert result.gate.reasons == ["missing_input"]
    sent_system = fake.calls[0].system or ""
    assert sent_system == SYSTEM_PROMPT


def test_router_prompt_tightens_missing_input_guidance() -> None:
    assert "write a note about today's meeting" in SYSTEM_PROMPT
    assert "without inventing details" in SYSTEM_PROMPT
    assert 'set "missing_input" to true' in SYSTEM_PROMPT


def test_route_strips_markdown_code_fences() -> None:
    fenced = f"```json\n{_decision_json(task_type='summarize')}\n```"
    fake = FakeLLMClient([fenced])
    result = route_request("Summarize this", fake)
    assert result.decision is not None
    assert result.decision.task_type == "summarize"
    assert result.gate.action == "execute"


def test_route_retries_once_on_invalid_json_and_bypasses_cache() -> None:
    fake = FakeLLMClient(["not valid json", _decision_json(task_type="plan")])
    result = route_request("Plan my day", fake, use_cache=True)
    assert result.attempts == 2
    assert result.decision is not None
    assert result.decision.task_type == "plan"
    assert result.gate.action == "execute"
    assert fake.calls[0].use_cache is True
    assert fake.calls[1].use_cache is False


def test_route_escalates_after_two_invalid_json_responses() -> None:
    fake = FakeLLMClient(["{broken", '{"task_type": "invalid"}'])
    result = route_request("Do something", fake)
    assert result.attempts == 2
    assert result.decision is None
    assert result.gate.action == "escalate"
    assert result.gate.reasons == ["invalid_json_after_retry"]
    assert result.error is not None


def test_route_escalates_when_all_providers_fail() -> None:
    fake = FakeLLMClient([LLMError("All LLM providers failed: groq: HTTP 429; gemini: HTTP 500")])
    result = route_request("Save a note", fake)
    assert result.attempts == 1
    assert result.decision is None
    assert result.gate.action == "escalate"
    assert result.gate.reasons == ["all_providers_failed"]
    assert "All LLM providers failed" in (result.error or "")


def test_route_empty_request_escalates_without_calling_llm() -> None:
    fake = FakeLLMClient([])
    result = route_request("   ", fake)
    assert result.attempts == 0
    assert result.decision is None
    assert result.gate.action == "escalate"
    assert result.gate.reasons == ["empty_request"]
    assert fake.calls == []
