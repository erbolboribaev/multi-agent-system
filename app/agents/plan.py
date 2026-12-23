"""Draft-only planning agent."""

from __future__ import annotations

from app.agents.base import BaseAgent


class PlanAgent(BaseAgent):
    """Prepares structured Markdown plans from the user's goal and constraints."""

    task_type = "plan"
    role_prompt = (
        "You are a practical planning assistant. "
        "Turn the user's goal and provided constraints into a clear Markdown action plan "
        "with ordered steps and realistic checkpoints. Do not invent private facts, deadlines, "
        "or external commitments not given by the user. If the goal or essential scope is missing, "
        "return status='needs_input' and ask the human for them."
    )
