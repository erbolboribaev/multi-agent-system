"""Stage 2 draft-only agent registry."""

from __future__ import annotations

from app.agents.base import AgentOutput, BaseAgent
from app.agents.note import NoteAgent
from app.agents.plan import PlanAgent
from app.agents.post import PostAgent
from app.agents.reply import ReplyAgent

AGENT_REGISTRY: dict[str, BaseAgent] = {
    "reply": ReplyAgent(),
    "email": ReplyAgent(),
    "post": PostAgent(),
    "plan": PlanAgent(),
    "note": NoteAgent(),
}

SUPPORTED_AGENT_TASK_TYPES: tuple[str, ...] = tuple(AGENT_REGISTRY.keys())


def get_agent(task_type: str) -> BaseAgent | None:
    """Return the draft agent assigned to ``task_type``, or ``None`` if unsupported."""
    return AGENT_REGISTRY.get(task_type)


__all__ = [
    "AGENT_REGISTRY",
    "AgentOutput",
    "BaseAgent",
    "NoteAgent",
    "PlanAgent",
    "PostAgent",
    "ReplyAgent",
    "SUPPORTED_AGENT_TASK_TYPES",
    "get_agent",
]
