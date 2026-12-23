"""Base agent interface, safety rules, and structured output model."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.llm import LLMClient
from app.schemas import LLMResponse

AgentStatus = Literal["draft", "needs_input"]

SAFETY_RULES = """Mandatory safety rules:
- You ONLY produce Markdown drafts saved locally for human review. NEVER send, publish, schedule, or delete anything, and never claim you did.
- NEVER invent facts, names, recipients, dates, times, numbers, quotes, links, attendees, or decisions that are not explicitly present in the user request or human-provided details.
- If essential details are missing (for example, "write a note about today's meeting" with no meeting content, or "reply to Alex" with no original message or desired answer), do NOT guess or fabricate placeholders filled with fake facts. Instead set "status" to "needs_input", leave "body" as "", list the missing facts in "missing_details", and ask a concise question in "question_for_human".
- Match the language of the user request (Uzbek, Russian, or English).
- Return ONLY a single valid JSON object (no markdown fences, no extra text) with exactly these keys:
  - "status": "draft" or "needs_input"
  - "title": short descriptive title (1 to 10 words)
  - "body": Markdown draft body when status is "draft", or "" when status is "needs_input"
  - "missing_details": JSON array of short strings listing missing facts (empty when status is "draft")
  - "question_for_human": concise question asking for the missing facts when status is "needs_input", or null when status is "draft"
"""

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _extract_json_text(raw_text: str) -> str:
    match = _CODE_FENCE_RE.match(raw_text)
    if match:
        return match.group(1)
    return raw_text.strip()


class AgentOutput(BaseModel):
    """Structured result returned by every Stage 2 draft agent."""

    model_config = ConfigDict(extra="forbid")

    status: AgentStatus
    title: str = Field(min_length=1, max_length=160)
    body: str = ""
    missing_details: list[str] = Field(default_factory=list)
    question_for_human: str | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> AgentOutput:
        self.title = self.title.strip()
        if not self.title:
            raise ValueError("title must not be empty")
        self.body = self.body.strip()
        self.missing_details = [item.strip() for item in self.missing_details if item.strip()]
        if self.question_for_human is not None:
            self.question_for_human = self.question_for_human.strip() or None

        if self.status == "draft":
            if not self.body:
                raise ValueError("draft output must include a non-empty body")
        else:
            if not self.question_for_human and not self.missing_details:
                raise ValueError(
                    "needs_input output must include question_for_human or missing_details"
                )
            if not self.question_for_human:
                joined = ", ".join(self.missing_details)
                self.question_for_human = f"Please provide the missing details: {joined}"
            self.body = ""
        return self


class BaseAgent:
    """Draft-only agent that enforces strict JSON output and fact-grounding."""

    task_type: str = "note"
    role_prompt: str = "You prepare clear local Markdown drafts."

    @property
    def system_prompt(self) -> str:
        return f"{self.role_prompt.strip()}\n\n{SAFETY_RULES.strip()}"

    def _build_user_prompt(self, request_text: str, extra_context: str | None) -> str:
        cleaned_request = request_text.strip()
        if extra_context and extra_context.strip():
            return (
                f"User request:\n{cleaned_request}\n\n"
                f"Human-provided details:\n{extra_context.strip()}\n\n"
                "Use ONLY the facts provided above."
            )
        return (
            f"User request:\n{cleaned_request}\n\n"
            "If any essential facts are missing, return status='needs_input' instead of inventing them."
        )

    def run(
        self,
        request_text: str,
        *,
        llm: LLMClient,
        extra_context: str | None = None,
        use_cache: bool = True,
    ) -> tuple[AgentOutput, LLMResponse | None]:
        """Generate a draft or escalate with ``needs_input`` when facts are missing."""
        base_prompt = self._build_user_prompt(request_text, extra_context)
        prompt = base_prompt
        last_response: LLMResponse | None = None
        last_error = ""

        for attempt in range(2):
            response = llm.complete(
                prompt,
                system=self.system_prompt,
                json_mode=True,
                use_cache=use_cache if attempt == 0 else False,
            )
            last_response = response
            try:
                data = json.loads(_extract_json_text(response.text))
                output = AgentOutput.model_validate(data)
                return output, response
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                last_error = str(exc).splitlines()[0][:200]
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous response was invalid ({last_error}). "
                    "Return ONLY a valid JSON object matching the exact schema."
                )

        return (
            AgentOutput(
                status="needs_input",
                title="Clarification needed",
                body="",
                missing_details=["valid structured agent output"],
                question_for_human=(
                    "I could not produce a verified draft from the model response. "
                    "Please clarify or provide the exact details you want included."
                ),
            ),
            last_response,
        )
