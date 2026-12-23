"""Tests for Pydantic schemas and configuration settings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas import Decision

ALL_TASK_TYPES = [
    "reply",
    "post",
    "plan",
    "note",
    "summarize",
    "translate",
    "research",
    "code",
    "email",
    "schedule",
    "question",
    "other",
]


@pytest.mark.parametrize("task_type", ALL_TASK_TYPES)
def test_decision_accepts_all_spec_task_types(task_type: str) -> None:
    decision = Decision.model_validate(
        {
            "task_type": task_type,
            "urgency": "medium",
            "action": "  handle request  ",
            "side_effect": "none",
            "missing_input": False,
            "confidence": {"task_type": 0.9, "urgency": 0.85, "action": 0.8},
        }
    )
    assert decision.task_type == task_type
    assert decision.action == "handle request"


@pytest.mark.parametrize("side_effect", ["none", "send", "publish", "delete"])
def test_decision_accepts_all_side_effects(side_effect: str) -> None:
    decision = Decision.model_validate(
        {
            "task_type": "email",
            "urgency": "low",
            "action": "process email",
            "side_effect": side_effect,
            "missing_input": False,
            "confidence": {"task_type": 0.95, "urgency": 0.9, "action": 0.9},
        }
    )
    assert decision.side_effect == side_effect


@pytest.mark.parametrize("missing_input", [False, True])
def test_decision_accepts_missing_input_bool(missing_input: bool) -> None:
    decision = Decision.model_validate(
        {
            "task_type": "translate",
            "urgency": "low",
            "action": "translate paragraph",
            "side_effect": "none",
            "missing_input": missing_input,
            "confidence": {"task_type": 0.95, "urgency": 0.9, "action": 0.9},
        }
    )
    assert decision.missing_input is missing_input


def test_decision_rejects_missing_missing_input_field() -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "task_type": "translate",
                "urgency": "low",
                "action": "translate paragraph",
                "side_effect": "none",
                "confidence": {"task_type": 0.95, "urgency": 0.9, "action": 0.9},
            }
        )


def test_decision_rejects_invalid_side_effect() -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "task_type": "email",
                "urgency": "low",
                "action": "send email",
                "side_effect": "external",
                "missing_input": False,
                "confidence": {"task_type": 0.9, "urgency": 0.9, "action": 0.9},
            }
        )


def test_decision_rejects_missing_side_effect() -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "task_type": "note",
                "urgency": "low",
                "action": "save note",
                "missing_input": False,
                "confidence": {"task_type": 0.9, "urgency": 0.9, "action": 0.9},
            }
        )


@pytest.mark.parametrize("bad_score", [-0.01, 1.01])
def test_decision_rejects_out_of_range_confidence(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "task_type": "plan",
                "urgency": "high",
                "action": "create plan",
                "side_effect": "none",
                "missing_input": False,
                "confidence": {"task_type": bad_score, "urgency": 0.9, "action": 0.9},
            }
        )


def test_decision_rejects_blank_action_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "task_type": "note",
                "urgency": "low",
                "action": "   ",
                "side_effect": "none",
                "missing_input": False,
                "confidence": {"task_type": 0.9, "urgency": 0.9, "action": 0.9},
            }
        )
    with pytest.raises(ValidationError):
        Decision.model_validate(
            {
                "task_type": "note",
                "urgency": "low",
                "action": "take note",
                "side_effect": "none",
                "missing_input": False,
                "confidence": {"task_type": 0.9, "urgency": 0.9, "action": 0.9},
                "unexpected": True,
            }
        )


def test_settings_defaults_and_secret_masking() -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="super-secret-groq",
        gemini_api_key="",
        vault_path="   ",
    )
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.confidence_threshold == 0.80
    assert settings.max_retry_after_seconds == 10.0
    assert str(settings.llm_db_path).replace("\\", "/") == "data/llm_state.db"
    assert str(settings.events_db_path).replace("\\", "/") == "data/events.db"
    assert settings.vault_path is None
    assert str(settings.resolved_vault_path()).replace("\\", "/") == "vault"
    assert settings.get_api_key("groq") == "super-secret-groq"
    assert settings.get_api_key("gemini") is None
    assert "super-secret-groq" not in repr(settings)
