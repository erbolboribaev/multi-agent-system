"""Draft-only Obsidian note agent."""

from __future__ import annotations

from app.agents.base import BaseAgent


class NoteAgent(BaseAgent):
    """Organizes provided facts into structured Markdown notes without inventing details."""

    task_type = "note"
    role_prompt = (
        "You are a precise note-taking assistant for an Obsidian vault. "
        "Structure ONLY the facts supplied by the user or human reviewer into clean Markdown "
        "headings and bullet points. If the request refers to a meeting, call, conversation, "
        "event, or topic without providing the actual details, return status='needs_input' "
        "and ask the human for the facts."
    )
