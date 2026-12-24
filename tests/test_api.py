"""Tests for the Stage 2 FastAPI server, WebSocket stream, and dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app, run_server
from app.store import EventStore
from app.vault import VaultWriter
from tests.conftest import FakeLLMClient


def _decision_json(**overrides: object) -> str:
    payload: dict[str, object] = {
        "task_type": "plan",
        "urgency": "low",
        "action": "create study plan",
        "side_effect": "none",
        "missing_input": False,
        "confidence": {"task_type": 0.95, "urgency": 0.90, "action": 0.92},
    }
    payload.update(overrides)
    return json.dumps(payload)


def _draft_json(title: str = "Plan draft", body: str = "Step 1: Start") -> str:
    return json.dumps(
        {
            "status": "draft",
            "title": title,
            "body": body,
            "missing_details": [],
            "question_for_human": None,
        }
    )


def _needs_input_json(question: str = "What happened in the meeting?") -> str:
    return json.dumps(
        {
            "status": "needs_input",
            "title": "Need details",
            "body": "",
            "missing_details": ["meeting notes"],
            "question_for_human": question,
        }
    )


def _make_client(
    tmp_path: Path,
    outcomes: list[str],
    daily_usage: list[dict[str, object]] | None = None,
) -> tuple[TestClient, Path]:
    vault_dir = tmp_path / "vault"
    settings = Settings(
        _env_file=None,
        confidence_threshold=0.80,
        vault_path=vault_dir,
        llm_db_path=tmp_path / "llm.db",
        events_db_path=tmp_path / "events.db",
    )
    app = create_app(
        settings=settings,
        llm=FakeLLMClient(outcomes, daily_usage=daily_usage),
        store=EventStore(tmp_path / "events.db"),
        vault=VaultWriter(vault_dir),
    )
    return TestClient(app), vault_dir


def test_dashboard_served_without_inner_html_and_loopback_enforced(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path, [])
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "Multi-Agent Orchestrator" in html
    assert "3D Agent Graph" in html
    assert "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js" in html
    assert "innerHTML" not in html
    assert "outerHTML" not in html
    assert "insertAdjacentHTML" not in html
    assert "document.write" not in html
    assert "textContent" in html
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js" in resp.headers["content-security-policy"]

    with pytest.raises(ValueError, match="non-loopback"):
        run_server(host="0.0.0.0")


def test_auto_execute_saves_draft_and_broadcasts_websocket_events(tmp_path: Path) -> None:
    client, vault_dir = _make_client(
        tmp_path,
        [
            _decision_json(task_type="email", side_effect="none", missing_input=False),
            _draft_json(title="Follow-up email", body="Subject: Hello\n\nThanks for your time."),
        ],
    )
    with client.websocket_connect("/ws") as ws:
        resp = client.post("/api/requests", json={"text": "Draft a follow-up email thanking Sam"})
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "completed"
        assert data["effective_task_type"] == "email"
        assert data["vault_path"].endswith(".md")

        received_types = []
        for _ in range(5):
            frame = ws.receive_json()
            assert frame["type"] == "event"
            received_types.append(frame["event"]["event_type"])

    assert received_types == [
        "request_received",
        "routed",
        "gate_evaluated",
        "agent_started",
        "draft_saved",
    ]
    saved_files = list((vault_dir / "drafts" / "email").glob("*.md"))
    assert len(saved_files) == 1
    assert "Thanks for your time." in saved_files[0].read_text(encoding="utf-8")


def test_missing_input_escalates_then_human_provides_details_and_approves(tmp_path: Path) -> None:
    client, vault_dir = _make_client(
        tmp_path,
        [
            _decision_json(task_type="note", side_effect="none", missing_input=True),
            _draft_json(title="Today meeting", body="- Agreed to ship Stage 2."),
        ],
    )
    resp = client.post("/api/requests", json={"text": "write a note about today's meeting"})
    assert resp.status_code == 201
    req = resp.json()
    assert req["status"] == "pending_human"
    assert req["gate"]["reasons"] == ["missing_input"]
    assert not vault_dir.exists()

    approved = client.post(
        f"/api/requests/{req['request_id']}/decision",
        json={
            "action": "approve",
            "provided_details": "Agreed to ship Stage 2.",
        },
    )
    assert approved.status_code == 200
    done = approved.json()
    assert done["status"] == "completed"
    assert done["last_human_decision"]["action"] == "approve"
    saved_files = list((vault_dir / "drafts" / "note").glob("*.md"))
    assert len(saved_files) == 1
    content = saved_files[0].read_text(encoding="utf-8")
    assert "Agreed to ship Stage 2." in content
    assert "human_reviewed: true" in content


def test_agent_needs_input_escalates_without_writing_vault_file(tmp_path: Path) -> None:
    client, vault_dir = _make_client(
        tmp_path,
        [
            _decision_json(task_type="note", side_effect="none", missing_input=False),
            _needs_input_json("Which decisions were made in the meeting?"),
        ],
    )
    resp = client.post("/api/requests", json={"text": "write a note about today's meeting"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "pending_human"
    assert data["agent_question"] == "Which decisions were made in the meeting?"
    assert data["missing_details"] == ["meeting notes"]
    assert not vault_dir.exists()


def test_unsupported_task_type_escalates_and_human_can_correct_or_reject(tmp_path: Path) -> None:
    client, vault_dir = _make_client(
        tmp_path,
        [
            _decision_json(task_type="summarize", side_effect="none", missing_input=False),
            _draft_json(title="Summary note", body="- Only provided bullet"),
            _decision_json(task_type="post", side_effect="publish", missing_input=False),
        ],
    )
    first = client.post("/api/requests", json={"text": "Summarize: bullet A"}).json()
    assert first["status"] == "pending_human"
    assert first["gate"]["reasons"] == ["unsupported_task_type:summarize"]

    corrected = client.post(
        f"/api/requests/{first['request_id']}/decision",
        json={"action": "correct", "corrected_task_type": "note"},
    )
    assert corrected.status_code == 200
    assert corrected.json()["status"] == "completed"
    assert len(list((vault_dir / "drafts" / "note").glob("*.md"))) == 1

    second = client.post("/api/requests", json={"text": "Publish this launch post"}).json()
    assert second["status"] == "pending_human"
    assert second["gate"]["reasons"] == ["side_effect:publish"]

    rejected = client.post(
        f"/api/requests/{second['request_id']}/decision",
        json={"action": "reject", "note": "Do not publish"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert not (vault_dir / "drafts" / "post").exists()


def test_approving_send_escalation_only_saves_draft_and_usage_endpoint(tmp_path: Path) -> None:
    client, vault_dir = _make_client(
        tmp_path,
        [
            _decision_json(task_type="reply", side_effect="send", missing_input=False),
            _draft_json(title="Reply draft", body="Draft reply text."),
        ],
        daily_usage=[
            {
                "day": "2026-12-23",
                "provider": "groq",
                "requests": 4,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            }
        ],
    )
    resp = client.post("/api/requests", json={"text": "Send reply: thanks!"})
    req = resp.json()
    assert req["status"] == "pending_human"
    assert req["gate"]["reasons"] == ["side_effect:send"]

    approved = client.post(
        f"/api/requests/{req['request_id']}/decision",
        json={"action": "approve"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "completed"
    saved = list((vault_dir / "drafts" / "reply").glob("*.md"))
    assert len(saved) == 1
    assert "side_effect: none" in saved[0].read_text(encoding="utf-8")
    assert "draft: true" in saved[0].read_text(encoding="utf-8")

    usage = client.get("/api/usage").json()
    assert usage["usage"][0]["total_tokens"] == 150
