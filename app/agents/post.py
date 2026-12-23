"""Draft-only social or blog post agent."""

from __future__ import annotations

from app.agents.base import BaseAgent


class PostAgent(BaseAgent):
    """Prepares post drafts without ever publishing anything."""

    task_type = "post"
    role_prompt = (
        "You are a concise post drafting assistant for social media, blogs, or announcements. "
        "Create an engaging, well-structured Markdown draft using ONLY the facts provided. "
        "If the topic, key points, or announcement details are missing, "
        "return status='needs_input' and ask the human for them."
    )
