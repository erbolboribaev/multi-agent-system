# Multi-Agent Orchestrator

![tests](https://github.com/erbolboribaev/multi-agent-system/actions/workflows/tests.yml/badge.svg)

A local personal orchestrator for Uzbek, Russian, and English requests. It classifies each request with an LLM into a structured `Decision`, decides via a deterministic gate whether to run automatically or escalate to a human, executes draft-only agents for supported tasks, saves Markdown drafts to an Obsidian vault, and streams every step live to a local web dashboard.

> Principle: the model decides, the code acts, the human stays in control.

## What Is Implemented

This repository currently implements Stages 1 and 2 of [SPEC.md](SPEC.md), plus an initial Stage 3 evaluation dataset and runner (`evals/`):

- **Structured router (`app/router.py`)**: One JSON-mode LLM call producing a validated `Decision` (`task_type`, `urgency`, `action`, `side_effect`, `missing_input`, and per-field confidence scores). Strips outer Markdown code fences if returned, retries once bypassing cache on invalid JSON or validation error, and escalates on persistent failure or provider errors.
- **Execution gate (`app/gate.py`)**: Escalates if the decision is missing, `side_effect` is not `"none"`, `missing_input` is `true`, `task_type` is `"other"`, or any confidence score is below `CONFIDENCE_THRESHOLD`. Otherwise marks the request for execution. No keyword matching is performed on `decision.action`.
- **Multi-provider LLM client (`app/llm.py`)**: Calls Groq first and falls back to Google Gemini on HTTP 429, HTTP 5xx, or network errors. Respects `Retry-After` (capped by `max_retry_after_seconds`, default `10.0`), caches responses in SQLite keyed by SHA-256 of `(model, system, prompt)`, and counts daily requests and tokens per provider in `data/llm_state.db`.
- **CLI (`app/cli.py`)**: Stage 1 command-line interface to classify a request and inspect daily provider usage.
- **Four draft-only agents (`app/agents/`)**: `ReplyAgent` (handles `reply` and `email` drafts), `PostAgent` (`post`), `PlanAgent` (`plan`), and `NoteAgent` (`note`). Each agent enforces structured JSON output (`status: "draft" | "needs_input"`), retries once on invalid JSON, and asks the human for missing details instead of inventing facts.
- **Append-only event store (`app/store.py`)**: SQLite database (`data/events.db`, WAL mode) using only `INSERT` and `SELECT` statements. Folds immutable events into each request's current status (`processing`, `pending_human`, `completed`, `rejected`, `error`).
- **Draft-only vault writer (`app/vault.py`)**: Saves Markdown drafts with YAML frontmatter under `<VAULT_PATH>/drafts/<task_type>/YYYY-MM-DD-<slug>-<short_id>.md` (defaulting to `./vault`). Uses exclusive file creation (`mode="x"`), collision suffixes (`-2`, `-3`, ...), Windows-safe slug sanitization, and path-traversal checks.
- **FastAPI server & live dashboard (`app/main.py`, `static/dashboard.html`)**: Local REST API and WebSocket event stream bound strictly to loopback (`127.0.0.1`). The single static HTML page (vanilla JS, no build step) lets you submit requests, view daily provider usage, monitor events live, and **approve**, **correct** `task_type`, or **reject** escalated requests while optionally providing missing details.

## Architecture

```mermaid
flowchart LR
    U[User / Dashboard / CLI] --> API[FastAPI app/main.py]
    API --> R[Router app/router.py]
    R --> LLM[LLM Client app/llm.py]
    LLM --> G1[Groq API]
    LLM --> G2[Gemini API]
    LLM --> C[(data/llm_state.db)]
    R --> G[Gate app/gate.py]
    G -->|escalate or unsupported type| H[Human Review Queue]
    H -->|approve / correct + details| A[Draft Agents app/agents/]
    H -->|reject| S[(data/events.db)]
    G -->|execute + supported type| A
    A -->|needs_input| H
    A -->|draft| V[Vault Writer app/vault.py]
    V --> MD[(vault/drafts/task_type/*.md)]
    API --> S
    API --> WS[WebSocket /ws]
    WS --> UI[static/dashboard.html]
```

### Project Layout

```text
app/
  agents/
    __init__.py      Agent registry (reply, email -> ReplyAgent, post, plan, note)
    base.py          AgentOutput schema, shared safety rules, retry logic
    note.py          Draft-only Obsidian note agent
    plan.py          Draft-only planning agent
    post.py          Draft-only post agent
    reply.py         Draft-only reply and email agent
  cli.py             Stage 1 CLI (routing, gating, usage)
  config.py          Pydantic Settings loaded from environment and .env
  gate.py            Deterministic auto-execute vs. escalate policy
  llm.py             Groq/Gemini client with SQLite cache, fallback, daily counters
  main.py            FastAPI app, Orchestrator, WebSocket broadcaster, loopback runner
  router.py          Structured Decision classification and retry
  schemas.py         Pydantic v2 models shared across modules
  store.py           Append-only SQLite event store
  vault.py           Non-overwriting Markdown draft writer
evals/
  run.py             Resumable Stage 3 evaluation runner
  tasks.jsonl        30 human-reviewed evaluation tasks (10 UZ, 10 RU, 10 EN)
static/
  dashboard.html     Single-file dashboard (vanilla JS + WebSocket)
tests/               pytest suite using FakeLLMClient and httpx.MockTransport
```

## Setup on Windows

Requirements: Windows 11, Python 3.11+, and at least one free-tier API key from Groq or Google Gemini. No Docker, Node.js, or local LLM is required.

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in your API keys (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Configuration variables (from `.env.example` and `app/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | none | Primary provider API key (stored as `SecretStr`) |
| `GEMINI_API_KEY` | none | Fallback provider API key (stored as `SecretStr`) |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat completions model |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini generateContent model |
| `VAULT_PATH` | `./vault` | Target Obsidian vault directory (git-ignored when inside repo) |
| `CONFIDENCE_THRESHOLD` | `0.80` | Minimum required confidence for `task_type`, `urgency`, and `action` |
| `LLM_DB_PATH` | `data/llm_state.db` | SQLite path for LLM response cache and daily usage |
| `EVENTS_DB_PATH` | `data/events.db` | SQLite path for the append-only event store |

## How to Run

### Web Dashboard (Stage 2)

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Or with Uvicorn directly:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser. `run_server()` refuses to bind to non-loopback hosts.

HTTP and WebSocket endpoints:

- `GET /` — serves `static/dashboard.html` with `X-Content-Type-Options: nosniff` and a Content-Security-Policy header
- `POST /api/requests` — submit `{"text": "...", "use_cache": true}`
- `GET /api/requests` — list folded request states
- `GET /api/requests/{request_id}` — get one request with full event history
- `POST /api/requests/{request_id}/decision` — submit `{"action": "approve" | "correct" | "reject", "corrected_task_type": "...", "provided_details": "...", "note": "..."}`
- `GET /api/events` — list recent append-only events
- `GET /api/usage` — daily request and token counts per provider
- `WS /ws` — broadcasts every appended event in real time

### CLI (Stage 1)

```powershell
.\.venv\Scripts\python.exe -m app.cli "Plan a 5-day Python study schedule for a beginner"
.\.venv\Scripts\python.exe -m app.cli "Bugungi uchrashuv haqida qayd yoz" --json
.\.venv\Scripts\python.exe -m app.cli "Draft an email thanking Sam" --no-cache
.\.venv\Scripts\python.exe -m app.cli --usage
```

### Tests

All tests use `FakeLLMClient` or `httpx.MockTransport` and never call real LLM APIs:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Evaluation

Initial router evaluation was run once via `evals/run.py` on **30 human-reviewed tasks** (`evals/tasks.jsonl`: 10 UZ, 10 RU, 10 EN) using **Groq `openai/gpt-oss-20b`** (single run):

| Metric | Result |
| --- | --- |
| `task_type` | 93.3% (28/30) |
| `side_effect` | 100% (30/30) |
| `missing_input` | 96.7% (29/30) |
| Exact match | 90% (27/30) |
| Latency p50 | 781 ms |
| Latency p95 | 1072 ms |

The sample is small, results vary between runs, and the 300-task target is not reached yet.

### Hard set (50 tasks, single run)

Typos, mixed languages, negations and vague references. task_type 45/50, side_effect 50/50,
missing_input 46/50, exact match 43/50, p50 1055 ms, p95 1802 ms.
Most sentences were AI-drafted and human-reviewed. Two labels were corrected after
seeing model output, so treat these numbers as indicative.

## Safety Rules

- **Drafts only**: Agents never send emails/messages, publish posts, schedule events, or delete files. Even when a human approves a request that was flagged with `side_effect` set to `send`, `publish`, or `delete`, the system only saves a local Markdown draft with `side_effect: none` and `draft: true`.
- **No overwriting or deleting in the vault**: `VaultWriter` only creates new files using exclusive open (`mode="x"`), adds numeric suffixes on collision, sanitizes slugs for Windows, and validates that resolved paths remain inside `VAULT_PATH`. It has no delete or overwrite methods.
- **No invented facts**: The router prompt flags missing facts and omitted event content as `missing_input: true` (for example, `"write a note about today's meeting"` without details). Agents carry shared safety rules prohibiting fabricated names, dates, numbers, attendees, or decisions; if details are missing, the agent returns `status: "needs_input"` with `question_for_human` and no file is written to the vault.
- **Append-only audit trail**: `app/store.py` records every step and human decision using `INSERT` and `SELECT` only.
- **Loopback-only server**: `app/main.py` binds to `127.0.0.1` by default and rejects non-loopback hosts in `run_server()`.
- **XSS-safe dashboard rendering**: `static/dashboard.html` builds DOM elements with `document.createElement` and sets all dynamic user/LLM/event content via `textContent` (no `innerHTML`, `outerHTML`, `insertAdjacentHTML`, or `document.write`).
- **Secret and data hygiene**: API keys are stored in `.env` (git-ignored) and wrapped in `SecretStr`. Local runtime data (`data/`, `*.db`, `vault/`) is git-ignored.

## Current Limitations

- **Limited agent coverage**: Only `reply` (also used for `email` drafts), `post`, `plan`, and `note` have agents. Requests classified as `summarize`, `translate`, `research`, `code`, `schedule`, or `question` escalate as `unsupported_task_type:<type>`.
- **Later stages not implemented**: Beyond the initial evaluation dataset and runner (`evals/`), the remaining items described in `SPEC.md` (Stages 3–5)—reaching the 300-task evaluation target, local embedding hybrid router and calibration, DAG planner, critic agent, sandboxed code agent, and retraining from human decisions—are not implemented yet.
- **CLI scope**: `python -m app.cli` only runs Stage 1 routing, gating, and usage reporting; it does not run agents, save drafts to the vault, or write to `data/events.db`.
- **Dashboard draft viewing**: The dashboard shows the saved draft file path rather than an inline Markdown viewer/editor.
- **No dashboard authentication**: Access control relies on binding strictly to `127.0.0.1`.
- **External API dependency**: Real requests require a valid Groq or Gemini API key and internet access; if all configured providers fail, an `error` event is recorded and there is no automatic background retry queue.
- **LLM reliability**: Structural validation (`Decision`, `Gate`, `AgentOutput`) catches malformed output and explicit missing-input flags, but detecting subtle missing facts still depends on the LLM following the router and agent prompts.
- **Test warning**: Running `pytest` emits a `StarletteDeprecationWarning` because the installed `starlette.testclient` prefers `httpx2` over `httpx`.
