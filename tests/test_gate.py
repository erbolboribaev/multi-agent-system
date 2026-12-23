"""Tests for the execution gate policy."""

from __future__ import annotations

import pytest

from app.gate import evaluate_gate
from app.schemas import ConfidenceScores, Decision


def _make_decision(
    *,
    task_type: str = "note",
    urgency: str = "low",
    action: str = "save note",
    side_effect: str = "none",
    missing_input: bool = False,
    task_conf: float = 0.95,
    urgency_conf: float = 0.90,
    action_conf: float = 0.85,
) -> Decision:
    return Decision(
        task_type=task_type,  # type: ignore[arg-type]
        urgency=urgency,  # type: ignore[arg-type]
        action=action,
        side_effect=side_effect,  # type: ignore[arg-type]
        missing_input=missing_input,
        confidence=ConfidenceScores(
            task_type=task_conf,
            urgency=urgency_conf,
            action=action_conf,
        ),
    )


def test_executes_when_safe_and_above_threshold() -> None:
    result = evaluate_gate(_make_decision(task_conf=0.80, urgency_conf=0.80, action_conf=0.80), 0.80)
    assert result.action == "execute"
    assert result.reasons == []


@pytest.mark.parametrize("task_type", ["email", "post", "reply"])
def test_email_and_post_drafts_with_no_side_effect_execute_without_keyword_matching(
    task_type: str,
) -> None:
    # Even if action mentions words like "send" or "delete" or "publish",
    # the gate trusts side_effect and never does keyword matching on action text.
    decision = _make_decision(
        task_type=task_type,
        action="draft email about send and delete policy",
        side_effect="none",
    )
    result = evaluate_gate(decision, 0.80)
    assert result.action == "execute"
    assert result.reasons == []


@pytest.mark.parametrize("side_effect", ["send", "publish", "delete"])
def test_escalates_on_non_none_side_effect(side_effect: str) -> None:
    decision = _make_decision(task_type="email", action="process item", side_effect=side_effect)
    result = evaluate_gate(decision, 0.80)
    assert result.action == "escalate"
    assert f"side_effect:{side_effect}" in result.reasons


def test_escalates_when_missing_input_is_true() -> None:
    decision = _make_decision(
        task_type="translate",
        action="translate paragraph to English",
        side_effect="none",
        missing_input=True,
    )
    result = evaluate_gate(decision, 0.80)
    assert result.action == "escalate"
    assert "missing_input" in result.reasons


def test_escalates_on_other_task_type() -> None:
    decision = _make_decision(task_type="other", side_effect="none")
    result = evaluate_gate(decision, 0.80)
    assert result.action == "escalate"
    assert "task_type:other" in result.reasons


@pytest.mark.parametrize("field", ["task_conf", "urgency_conf", "action_conf"])
def test_escalates_when_any_confidence_is_below_threshold(field: str) -> None:
    kwargs = {field: 0.79}
    result = evaluate_gate(_make_decision(**kwargs), 0.80)
    assert result.action == "escalate"
    assert any(r.startswith("low_confidence:") for r in result.reasons)


def test_escalates_when_decision_is_none() -> None:
    result = evaluate_gate(None, 0.80)
    assert result.action == "escalate"
    assert result.reasons == ["invalid_decision"]
