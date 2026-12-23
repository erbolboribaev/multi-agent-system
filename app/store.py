"""Append-only SQLite event store for orchestrator requests and human decisions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "request_id": row["request_id"],
        "event_type": row["event_type"],
        "payload": json.loads(row["payload_json"]),
        "created_at": row["created_at"],
    }


def _fold_request(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive the current state of a request by folding its append-only events."""
    state: dict[str, Any] = {
        "request_id": events[0]["request_id"],
        "text": "",
        "status": "processing",
        "decision": None,
        "gate": None,
        "effective_task_type": None,
        "provider": None,
        "model": None,
        "cached": False,
        "attempts": 0,
        "agent_question": None,
        "missing_details": [],
        "vault_path": None,
        "draft_title": None,
        "human_decisions": [],
        "last_human_decision": None,
        "error": None,
        "created_at": events[0]["created_at"],
        "updated_at": events[-1]["created_at"],
        "last_event_id": events[-1]["id"],
        "events_count": len(events),
    }

    for event in events:
        etype = event["event_type"]
        payload = event["payload"]
        state["updated_at"] = event["created_at"]
        state["last_event_id"] = event["id"]

        if etype == "request_received":
            state["text"] = str(payload.get("text", ""))
            state["created_at"] = event["created_at"]
            state["status"] = "processing"
        elif etype == "routed":
            decision = payload.get("decision")
            state["decision"] = decision
            if isinstance(decision, dict):
                state["effective_task_type"] = decision.get("task_type")
            state["provider"] = payload.get("provider")
            state["model"] = payload.get("model")
            state["cached"] = bool(payload.get("cached", False))
            state["attempts"] = int(payload.get("attempts", 0) or 0)
            if payload.get("error"):
                state["error"] = str(payload["error"])
        elif etype == "gate_evaluated":
            state["gate"] = payload
            if payload.get("action") == "escalate":
                state["status"] = "pending_human"
            else:
                state["status"] = "processing"
        elif etype == "agent_started":
            state["status"] = "processing"
            if payload.get("task_type"):
                state["effective_task_type"] = payload["task_type"]
            state["agent_question"] = None
            state["missing_details"] = []
            state["error"] = None
        elif etype == "agent_needs_input":
            state["status"] = "pending_human"
            state["agent_question"] = payload.get("question_for_human")
            state["missing_details"] = list(payload.get("missing_details") or [])
        elif etype == "draft_saved":
            state["status"] = "completed"
            state["vault_path"] = payload.get("vault_path")
            state["draft_title"] = payload.get("title")
            state["agent_question"] = None
            state["missing_details"] = []
            state["error"] = None
        elif etype == "human_decision":
            state["human_decisions"].append(
                {
                    "id": event["id"],
                    "created_at": event["created_at"],
                    **payload,
                }
            )
            state["last_human_decision"] = state["human_decisions"][-1]
            action = payload.get("action")
            if action == "reject":
                state["status"] = "rejected"
            elif action in ("approve", "correct"):
                state["status"] = "processing"
                if payload.get("corrected_task_type"):
                    state["effective_task_type"] = payload["corrected_task_type"]
        elif etype == "error":
            state["status"] = "error"
            state["error"] = str(payload.get("message", "unknown error"))

    return state


class EventStore:
    """Append-only SQLite store containing only ``INSERT`` and ``SELECT`` queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_events_request_id
                ON events (request_id, id)
                """
            )

    def append_event(
        self,
        request_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Append one immutable event record and return the stored event."""
        timestamp = created_at or _utc_now_iso()
        serialized = json.dumps(payload, ensure_ascii=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO events (request_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (request_id, event_type, serialized, timestamp),
            )
            event_id = int(cursor.lastrowid)
        return {
            "id": event_id,
            "request_id": request_id,
            "event_type": event_type,
            "payload": payload,
            "created_at": timestamp,
        }

    def list_events(
        self,
        *,
        request_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return events ordered chronologically by event ``id``."""
        bounded = max(1, min(limit, 1000))
        with self._connect() as conn:
            if request_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, request_id, event_type, payload_json, created_at
                    FROM events
                    WHERE request_id = ?
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (request_id, bounded),
                ).fetchall()
                return [_row_to_event(row) for row in rows]

            rows = conn.execute(
                """
                SELECT id, request_id, event_type, payload_json, created_at
                FROM events
                ORDER BY id DESC
                LIMIT ?
                """,
                (bounded,),
            ).fetchall()
        events = [_row_to_event(row) for row in rows]
        events.reverse()
        return events

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        """Return the folded state and event history for one request."""
        events = self.list_events(request_id=request_id, limit=1000)
        if not events:
            return None
        state = _fold_request(events)
        state["events"] = events
        return state

    def list_requests(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return folded states for all requests, most recently updated first."""
        bounded = max(1, min(limit, 500))
        with self._connect() as conn:
            id_rows = conn.execute(
                """
                SELECT request_id, MAX(id) AS last_id
                FROM events
                GROUP BY request_id
                ORDER BY last_id DESC
                LIMIT ?
                """,
                (bounded,),
            ).fetchall()
            request_ids = [row["request_id"] for row in id_rows]
            if not request_ids:
                return []
            placeholders = ",".join("?" for _ in request_ids)
            event_rows = conn.execute(
                f"""
                SELECT id, request_id, event_type, payload_json, created_at
                FROM events
                WHERE request_id IN ({placeholders})
                ORDER BY id ASC
                """,
                request_ids,
            ).fetchall()

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in event_rows:
            event = _row_to_event(row)
            grouped.setdefault(event["request_id"], []).append(event)

        return [_fold_request(grouped[req_id]) for req_id in request_ids if req_id in grouped]
