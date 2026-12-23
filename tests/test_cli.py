"""Tests for the Stage 1 command-line interface."""

from __future__ import annotations

import json

import pytest

from app.cli import main
from app.config import Settings
from app.llm import LLMError
from tests.conftest import FakeLLMClient


def _sample_decision_json(side_effect: str = "none") -> str:
    return json.dumps(
        {
            "task_type": "email",
            "urgency": "low",
            "action": "draft a follow-up email",
            "side_effect": side_effect,
            "missing_input": False,
            "confidence": {"task_type": 0.94, "urgency": 0.88, "action": 0.91},
        }
    )


def test_cli_json_output_and_no_cache(
    capsys: pytest.CaptureFixture[str], tmp_settings: Settings
) -> None:
    fake = FakeLLMClient([_sample_decision_json("none")])
    code = main(
        ["Draft an email to Sam", "--json", "--no-cache"],
        llm=fake,
        settings=tmp_settings,
    )
    assert code == 0
    assert fake.calls[0].use_cache is False
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision"]["task_type"] == "email"
    assert payload["decision"]["side_effect"] == "none"
    assert payload["gate"]["action"] == "execute"


def test_cli_human_output_on_provider_failure_escalates(
    capsys: pytest.CaptureFixture[str], tmp_settings: Settings
) -> None:
    fake = FakeLLMClient([LLMError("All LLM providers failed: groq: HTTP 500")])
    code = main(["Check my schedule"], llm=fake, settings=tmp_settings)
    assert code == 0
    out = capsys.readouterr().out
    assert "Gate: escalate (all_providers_failed)" in out
    assert "All LLM providers failed" in out


def test_cli_usage_output(capsys: pytest.CaptureFixture[str], tmp_settings: Settings) -> None:
    fake = FakeLLMClient(
        daily_usage=[
            {
                "day": "2026-12-23",
                "provider": "groq",
                "requests": 3,
                "prompt_tokens": 120,
                "completion_tokens": 60,
                "total_tokens": 180,
            }
        ]
    )
    code = main(["--usage"], llm=fake, settings=tmp_settings)
    assert code == 0
    out = capsys.readouterr().out
    assert "groq" in out
    assert "180" in out
    assert fake.calls == []
