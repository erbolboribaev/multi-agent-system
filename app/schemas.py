"""Pydantic v2 data models shared across the orchestrator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TaskType = Literal[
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

Urgency = Literal["low", "medium", "high"]
SideEffect = Literal["none", "send", "publish", "delete"]
GateAction = Literal["execute", "escalate"]


class ConfidenceScores(BaseModel):
    """Per-field confidence scores reported by the router LLM."""

    model_config = ConfigDict(extra="forbid")

    task_type: float = Field(ge=0.0, le=1.0)
    urgency: float = Field(ge=0.0, le=1.0)
    action: float = Field(ge=0.0, le=1.0)


class Decision(BaseModel):
    """Structured classification decision produced by the router."""

    model_config = ConfigDict(extra="forbid")

    task_type: TaskType
    urgency: Urgency
    action: str = Field(min_length=1, max_length=200)
    side_effect: SideEffect
    missing_input: bool
    confidence: ConfidenceScores

    @field_validator("action")
    @classmethod
    def _strip_action(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("action must not be empty or whitespace")
        return stripped


class GateResult(BaseModel):
    """Outcome of the execution gate policy."""

    action: GateAction
    reasons: list[str] = Field(default_factory=list)


class LLMResponse(BaseModel):
    """Normalized response returned by an LLM client implementation."""

    text: str
    provider: str
    model: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class RouteResult(BaseModel):
    """End-to-end result of routing a user request through LLM and gate."""

    decision: Decision | None
    gate: GateResult
    provider: str | None = None
    model: str | None = None
    cached: bool = False
    attempts: int = Field(default=0, ge=0)
    error: str | None = None
