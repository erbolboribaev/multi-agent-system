"""Tests for Stage 2 draft-only, fact-grounded agents."""

from __future__ import annotations

import json

import pytest

from app.agents import BaseAgent, get_agent
from app.agents.base import SAFETY_RULES
from tests.conftest import FakeLLMClient


@pytest.mark.parametrize("task_type", ["reply", "email", "post", "plan", "note"])
def test_supported_agents_return_draft_and_enforce_safety_rules(task_type: str) -> None:
    agent = get_agent(task_type)
    assert agent is not None
    payload = json.dumps(
        {
            "status": "draft",
            "title": "Sample draft",
            "body": "## Content\n\n- Fact from user",
            "missing_details": [],
            "question_for_human": None,
        }
    )
    fake = FakeLLMClient([payload])
    output, response = agent.run("Create draft with fact from user", llm=fake)

    assert response is not None
    assert output.status == "draft"
    assert output.title == "Sample draft"
    assert "Fact from user" in output.body
    system = fake.calls[0].system or ""
    assert "NEVER send, publish, schedule, or delete" in system
    assert "NEVER invent facts" in system
    assert SAFETY_RULES.strip() in system


@pytest.mark.parametrize("unsupported", ["summarize", "translate", "research", "code", "schedule", "question", "other"])
def test_unsupported_task_types_return_none(unsupported: str) -> None:
    assert get_agent(unsupported) is None


def test_agent_escalates_with_needs_input_when_facts_are_missing() -> None:
    agent = get_agent("note")
    assert agent is not None
    fake = FakeLLMClient(
        [
            json.dumps(
                {
                    "status": "needs_input",
                    "title": "Meeting details needed",
                    "body": "should be cleared",
                    "missing_details": ["attendees", "key decisions", "action items"],
                    "question_for_human": "What happened in today's meeting?",
                }
            )
        ]
    )
    output, _ = agent.run("write a note about today's meeting", llm=fake)
    assert output.status == "needs_input"
    assert output.body == ""
    assert output.question_for_human == "What happened in today's meeting?"
    assert output.missing_details == ["attendees", "key decisions", "action items"]


def test_agent_includes_human_provided_details_in_prompt() -> None:
    agent = get_agent("note")
    assert agent is not None
    fake = FakeLLMClient(
        [
            json.dumps(
                {
                    "status": "draft",
                    "title": "Today's meeting",
                    "body": "- Agreed on v2 launch date",
                    "missing_details": [],
                    "question_for_human": None,
                }
            )
        ]
    )
    output, _ = agent.run(
        "write a note about today's meeting",
        llm=fake,
        extra_context="We agreed on v2 launch date.",
    )
    assert output.status == "draft"
    assert "Human-provided details:" in fake.calls[0].prompt
    assert "We agreed on v2 launch date." in fake.calls[0].prompt


def test_agent_retries_once_on_invalid_json_then_needs_input() -> None:
    agent = BaseAgent()
    fake = FakeLLMClient(["not json", '{"status": "draft", "title": "Oops", "body": ""}'])
    output, _ = agent.run("Write something", llm=fake)
    assert len(fake.calls) == 2
    assert fake.calls[0].use_cache is True
    assert fake.calls[1].use_cache is False
    assert output.status == "needs_input"
    assert output.body == ""
    assert output.question_for_human is not None
