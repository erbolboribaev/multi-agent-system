"""Draft-only reply and email agent."""

from __future__ import annotations

from app.agents.base import BaseAgent


class ReplyAgent(BaseAgent):
    """Prepares reply and email drafts without ever sending messages."""

    task_type = "reply"
    role_prompt = (
        "You are a careful reply and email drafting assistant. "
        "Write clear, polite message drafts (with a Subject line for emails when appropriate) "
        "based strictly on the provided message context and desired outcome. "
        "If the original message or the key points to communicate are missing, "
        "return status='needs_input' and ask the human for them."
    )
