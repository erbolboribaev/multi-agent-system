"""Tests for the append-only SQLite event store."""

from __future__ import annotations

import inspect
from pathlib import Path

from app import store as store_module
from app.store import EventStore


def test_append_only_events_and_request_folding(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")

    store.append_event("req-1", "request_received", {"text": "Write a note about today's meeting"})
    store.append_event(
        "req-1",
        "routed",
        {
            "decision": {
                "task_type": "note",
                "urgency": "low",
                "action": "write meeting note",
                "side_effect": "none",
                "missing_input": True,
                "confidence": {"task_type": 0.9, "urgency": 0.85, "action": 0.9},
            },
            "provider": "fake",
            "model": "fake-model",
            "cached": False,
            "attempts": 1,
        },
    )
    store.append_event("req-1", "gate_evaluated", {"action": "escalate", "reasons": ["missing_input"]})

    pending = store.get_request("req-1")
    assert pending is not None
    assert pending["status"] == "pending_human"
    assert pending["gate"]["reasons"] == ["missing_input"]
    assert pending["events_count"] == 3

    store.append_event(
        "req-1",
        "human_decision",
        {"action": "approve", "provided_details": "Discussed v2 roadmap."},
    )
    store.append_event("req-1", "agent_started", {"task_type": "note"})
    store.append_event(
        "req-1",
        "draft_saved",
        {"vault_path": "vault/drafts/note/2026-12-23-meeting-req-1.md", "title": "Meeting"},
    )

    completed = store.get_request("req-1")
    assert completed is not None
    assert completed["status"] == "completed"
    assert completed["vault_path"].endswith("meeting-req-1.md")
    assert len(completed["human_decisions"]) == 1
    assert completed["human_decisions"][0]["action"] == "approve"
    assert [e["event_type"] for e in completed["events"]] == [
        "request_received",
        "routed",
        "gate_evaluated",
        "human_decision",
        "agent_started",
        "draft_saved",
    ]


def test_list_requests_orders_by_latest_activity_and_reject_state(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")

    store.append_event("req-a", "request_received", {"text": "First"})
    store.append_event("req-b", "request_received", {"text": "Second"})
    store.append_event("req-a", "human_decision", {"action": "reject", "note": "Not needed"})

    requests = store.list_requests()
    assert [r["request_id"] for r in requests] == ["req-a", "req-b"]
    assert requests[0]["status"] == "rejected"
    assert requests[0]["last_human_decision"]["note"] == "Not needed"


def test_store_module_is_strictly_append_only() -> None:
    source = inspect.getsource(store_module)
    for forbidden in ("DELETE FROM", "UPDATE events", "DROP TABLE"):
        assert forbidden not in source.upper()
