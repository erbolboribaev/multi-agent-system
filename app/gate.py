"""Execution gate policy deciding whether to auto-execute or escalate."""

from __future__ import annotations

from app.schemas import Decision, GateResult


def evaluate_gate(decision: Decision | None, threshold: float) -> GateResult:
    """Evaluate a routing decision against escalation rules.

    Escalates when:
    - ``decision`` is ``None`` (missing or invalid decision),
    - ``decision.side_effect`` is not ``"none"``,
    - ``decision.missing_input`` is ``True``,
    - ``decision.task_type`` is ``"other"``, or
    - any confidence score is below ``threshold``.

    Email and post drafts with ``side_effect == "none"`` and ``missing_input == False``
    execute automatically. No keyword matching is performed on ``decision.action``.
    """
    if decision is None:
        return GateResult(action="escalate", reasons=["invalid_decision"])

    reasons: list[str] = []

    if decision.side_effect != "none":
        reasons.append(f"side_effect:{decision.side_effect}")

    if decision.missing_input:
        reasons.append("missing_input")

    if decision.task_type == "other":
        reasons.append("task_type:other")

    for field_name in ("task_type", "urgency", "action"):
        score = getattr(decision.confidence, field_name)
        if score < threshold:
            reasons.append(f"low_confidence:{field_name}({score:.2f}<{threshold:.2f})")

    if reasons:
        return GateResult(action="escalate", reasons=reasons)
    return GateResult(action="execute", reasons=[])
