"""FastAPI server, WebSocket event broadcaster, and Stage 2 orchestrator.

Run locally bound to loopback only:
    python -m app.main
    # or: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import anyio
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents import get_agent
from app.config import Settings, load_settings
from app.llm import LLMClient, LLMError, MultiProviderLLMClient
from app.router import route_request
from app.schemas import TaskType
from app.store import EventStore
from app.vault import VaultError, VaultWriter

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class RequestCreate(BaseModel):
    """Payload for submitting a new user request."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=10_000)
    use_cache: bool = True

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty")
        return stripped


class HumanDecisionCreate(BaseModel):
    """Payload for approve, correct, or reject actions from the dashboard."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "correct", "reject"]
    corrected_task_type: TaskType | None = None
    provided_details: str | None = Field(default=None, max_length=10_000)
    note: str | None = Field(default=None, max_length=2_000)

    @field_validator("provided_details", "note")
    @classmethod
    def _clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ConnectionManager:
    """Tracks active WebSocket clients and broadcasts JSON events."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def broadcast_event(self, event: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        message = {"type": "event", "event": event}
        for connection in list(self._connections):
            try:
                await connection.send_json(message)
            except Exception:
                dead.append(connection)
        for connection in dead:
            self._connections.discard(connection)


class Orchestrator:
    """Coordinates routing, gating, draft-only agents, vault writes, and live events."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        store: EventStore | None = None,
        vault: VaultWriter | None = None,
        ws_manager: ConnectionManager | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._owns_llm = False
        self._store = store
        self._vault = vault
        self.ws_manager = ws_manager or ConnectionManager()

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = MultiProviderLLMClient(self.settings)
            self._owns_llm = True
        return self._llm

    @property
    def store(self) -> EventStore:
        if self._store is None:
            self._store = EventStore(self.settings.events_db_path)
        return self._store

    @property
    def vault(self) -> VaultWriter:
        if self._vault is None:
            self._vault = VaultWriter(self.settings.resolved_vault_path())
        return self._vault

    def close(self) -> None:
        if self._owns_llm and isinstance(self._llm, MultiProviderLLMClient):
            self._llm.close()

    async def _emit(
        self,
        request_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        event = self.store.append_event(request_id, event_type, payload)
        await self.ws_manager.broadcast_event(event)
        return event

    def _format_vault_path(self, saved_path: Path) -> str:
        cwd = Path.cwd().resolve()
        resolved = saved_path.resolve()
        if resolved.is_relative_to(cwd):
            return resolved.relative_to(cwd).as_posix()
        return resolved.as_posix()

    async def submit_request(self, text: str, *, use_cache: bool = True) -> dict[str, Any]:
        """Route a new request, auto-execute safe drafts, or escalate to a human."""
        request_id = uuid4().hex[:12]
        await self._emit(request_id, "request_received", {"text": text})

        route_result = await anyio.to_thread.run_sync(
            lambda: route_request(
                text,
                self.llm,
                threshold=self.settings.confidence_threshold,
                use_cache=use_cache,
            )
        )

        decision_dump = route_result.decision.model_dump() if route_result.decision else None
        await self._emit(
            request_id,
            "routed",
            {
                "decision": decision_dump,
                "provider": route_result.provider,
                "model": route_result.model,
                "cached": route_result.cached,
                "attempts": route_result.attempts,
                "error": route_result.error,
            },
        )

        gate = route_result.gate
        if gate.action == "escalate" or route_result.decision is None:
            await self._emit(
                request_id,
                "gate_evaluated",
                {"action": "escalate", "reasons": gate.reasons},
            )
            return self.store.get_request(request_id) or {}

        task_type = route_result.decision.task_type
        if get_agent(task_type) is None:
            await self._emit(
                request_id,
                "gate_evaluated",
                {
                    "action": "escalate",
                    "reasons": [f"unsupported_task_type:{task_type}"],
                },
            )
            return self.store.get_request(request_id) or {}

        await self._emit(
            request_id,
            "gate_evaluated",
            {"action": "execute", "reasons": []},
        )
        await self._run_agent(
            request_id=request_id,
            task_type=task_type,
            request_text=text,
            urgency=route_result.decision.urgency,
            extra_context=None,
            human_reviewed=False,
            use_cache=use_cache,
        )
        return self.store.get_request(request_id) or {}

    async def apply_human_decision(
        self,
        request_id: str,
        payload: HumanDecisionCreate,
    ) -> dict[str, Any]:
        """Record a human approve, correct, or reject decision and continue if approved."""
        request_state = self.store.get_request(request_id)
        if request_state is None:
            raise KeyError(request_id)

        if request_state["status"] != "pending_human":
            raise ValueError(
                f"Request {request_id} is '{request_state['status']}', not pending_human."
            )

        if payload.action == "correct" and payload.corrected_task_type is None:
            raise ValueError("corrected_task_type is required when action is 'correct'.")

        decision_data = request_state.get("decision") or {}
        if payload.action == "correct":
            target_task_type = payload.corrected_task_type
        else:
            target_task_type = request_state.get("effective_task_type") or decision_data.get(
                "task_type"
            )

        await self._emit(
            request_id,
            "human_decision",
            {
                "action": payload.action,
                "corrected_task_type": payload.corrected_task_type,
                "provided_details": payload.provided_details,
                "note": payload.note,
                "draft_only": True,
            },
        )

        if payload.action == "reject":
            return self.store.get_request(request_id) or {}

        if not isinstance(target_task_type, str) or get_agent(target_task_type) is None:
            await self._emit(
                request_id,
                "agent_needs_input",
                {
                    "title": "Unsupported task type",
                    "missing_details": ["supported task_type"],
                    "question_for_human": (
                        f"No Stage 2 agent exists for '{target_task_type or 'unknown'}'. "
                        "Correct the task_type to reply, email, post, plan, or note, or reject."
                    ),
                },
            )
            return self.store.get_request(request_id) or {}

        urgency = str(decision_data.get("urgency", "low"))
        await self._run_agent(
            request_id=request_id,
            task_type=target_task_type,
            request_text=str(request_state["text"]),
            urgency=urgency,
            extra_context=payload.provided_details,
            human_reviewed=True,
            use_cache=False,
        )
        return self.store.get_request(request_id) or {}

    async def _run_agent(
        self,
        *,
        request_id: str,
        task_type: str,
        request_text: str,
        urgency: str,
        extra_context: str | None,
        human_reviewed: bool,
        use_cache: bool,
    ) -> None:
        agent = get_agent(task_type)
        if agent is None:
            await self._emit(
                request_id,
                "error",
                {"message": f"No agent registered for task_type '{task_type}'"},
            )
            return

        await self._emit(
            request_id,
            "agent_started",
            {
                "task_type": task_type,
                "human_reviewed": human_reviewed,
                "draft_only": True,
            },
        )

        try:
            output, response = await anyio.to_thread.run_sync(
                lambda: agent.run(
                    request_text,
                    llm=self.llm,
                    extra_context=extra_context,
                    use_cache=use_cache,
                )
            )
        except LLMError as exc:
            await self._emit(request_id, "error", {"message": str(exc)})
            return

        if output.status == "needs_input":
            await self._emit(
                request_id,
                "agent_needs_input",
                {
                    "title": output.title,
                    "missing_details": output.missing_details,
                    "question_for_human": output.question_for_human,
                    "provider": response.provider if response else None,
                    "model": response.model if response else None,
                },
            )
            return

        try:
            saved_path = await anyio.to_thread.run_sync(
                lambda: self.vault.save_draft(
                    task_type=task_type,
                    title=output.title,
                    body=output.body,
                    request_id=request_id,
                    source_request=request_text,
                    urgency=urgency,
                    provider=response.provider if response else None,
                    model=response.model if response else None,
                    human_reviewed=human_reviewed,
                    extra_context=extra_context,
                )
            )
        except VaultError as exc:
            await self._emit(request_id, "error", {"message": str(exc)})
            return

        await self._emit(
            request_id,
            "draft_saved",
            {
                "task_type": task_type,
                "title": output.title,
                "vault_path": self._format_vault_path(saved_path),
                "provider": response.provider if response else None,
                "model": response.model if response else None,
                "human_reviewed": human_reviewed,
                "side_effect": "none",
            },
        )


def create_app(
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    store: EventStore | None = None,
    vault: VaultWriter | None = None,
) -> FastAPI:
    """Create and configure the Stage 2 FastAPI application."""
    orchestrator = Orchestrator(
        settings=settings,
        llm=llm,
        store=store,
        vault=vault,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            orchestrator.close()

    fastapi_app = FastAPI(title="Multi-Agent Orchestrator", lifespan=lifespan)
    fastapi_app.state.orchestrator = orchestrator

    @fastapi_app.get("/")
    async def dashboard() -> FileResponse:
        return FileResponse(
            DASHBOARD_PATH,
            media_type="text/html",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": (
                    "default-src 'self'; "
                    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js; "
                    "style-src 'self' 'unsafe-inline'; "
                    "connect-src 'self' ws://127.0.0.1:* ws://localhost:*"
                ),
            },
        )

    @fastapi_app.get("/api/requests")
    async def list_requests(limit: int = 100) -> JSONResponse:
        return JSONResponse({"requests": orchestrator.store.list_requests(limit=limit)})

    @fastapi_app.get("/api/requests/{request_id}")
    async def get_request(request_id: str) -> JSONResponse:
        data = orchestrator.store.get_request(request_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Request not found")
        return JSONResponse(data)

    @fastapi_app.post("/api/requests")
    async def create_request(payload: RequestCreate) -> JSONResponse:
        state = await orchestrator.submit_request(
            payload.text,
            use_cache=payload.use_cache,
        )
        return JSONResponse(state, status_code=201)

    @fastapi_app.post("/api/requests/{request_id}/decision")
    async def decide_request(
        request_id: str,
        payload: HumanDecisionCreate,
    ) -> JSONResponse:
        try:
            state = await orchestrator.apply_human_decision(request_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Request not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(state)

    @fastapi_app.get("/api/events")
    async def list_events(request_id: str | None = None, limit: int = 200) -> JSONResponse:
        events = orchestrator.store.list_events(request_id=request_id, limit=limit)
        return JSONResponse({"events": events})

    @fastapi_app.get("/api/usage")
    async def get_usage(day: str | None = None) -> JSONResponse:
        return JSONResponse({"usage": orchestrator.llm.get_daily_usage(day)})

    @fastapi_app.websocket("/ws")
    async def websocket_events(websocket: WebSocket) -> None:
        await orchestrator.ws_manager.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            orchestrator.ws_manager.disconnect(websocket)

    return fastapi_app


def run_server(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start Uvicorn bound strictly to localhost/loopback."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing to bind to non-loopback host: {host!r}")
    import uvicorn

    uvicorn.run("app.main:app", host=host, port=port, reload=reload)


app = create_app()

if __name__ == "__main__":
    run_server()
