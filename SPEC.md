# Multi-agent orchestrator: specification

## Goal
A local orchestrator: it classifies each user request with an LLM, routes it to an agent,
asks a human when confidence is low, saves results to an Obsidian vault and shows every
step on a live dashboard. Principle: the model decides, the code acts, the human stays in control.

## Constraints
- Windows 11, 8 GB RAM. No local LLM, no Docker and no Node.js in stages 1-2.
- Free LLM APIs only: Groq (primary), Google Gemini (fallback).
- Python 3.11+, FastAPI, Pydantic v2, httpx, SQLite (stdlib sqlite3), pytest.
- Dashboard: one static HTML file with vanilla JS and a WebSocket.
- All code comments, docstrings and messages in English.
- Secrets only in `.env` (git-ignored). Provide `.env.example`.

## Layout
    app/main.py          FastAPI routes and WebSocket
    app/llm.py           provider client, fallback, rate limit, cache
    app/schemas.py       Pydantic models
    app/router.py        one structured LLM call -> Decision
    app/gate.py          auto-execute or escalate
    app/agents/          base.py, reply.py, post.py, plan.py, note.py
    app/store.py         append-only event store (SQLite)
    app/vault.py         write Markdown files to the vault
    static/dashboard.html
    evals/tasks.jsonl, evals/run.py
    tests/

## Config (.env)
GROQ_API_KEY, GEMINI_API_KEY, GROQ_MODEL=openai/gpt-oss-20b,
GEMINI_MODEL=gemini-3.5-flash-lite, VAULT_PATH, CONFIDENCE_THRESHOLD=0.80

## Decision schema
- task_type: reply | post | plan | note | summarize | translate | research | code |
  email | schedule | question | other
- urgency: low | medium | high
- action: short string
- side_effect: none | send | publish | delete
- missing_input: boolean (true when the request refers to content that is not provided)
- confidence: object with a 0..1 score for each of task_type, urgency, action

Invalid JSON: retry once, then escalate to the human.

## Gate
Escalate if any confidence < CONFIDENCE_THRESHOLD, task_type is `other`, `side_effect`
is not `none`, or `missing_input` is `true`. Otherwise execute. Email and post drafts
with `side_effect` set to `none` and `missing_input` set to `false` execute automatically.
The human can approve, correct the task_type, or reject. Store every such decision.

## LLM client rules
- Cache responses by hash of (model, prompt).
- On HTTP 429 or 5xx: respect Retry-After, then switch provider. No endless retries.
- Count requests and tokens per provider per day and show them on the dashboard.
- Tests use a fake LLM client and never call a real API.

## Stages (finish and test one before starting the next)
1. Skeleton, config, LLM client, router, gate, CLI: `python -m app.cli "text"`.
   Done when: pytest passes and 10 manual requests in UZ/RU/EN return a valid Decision.
2. Four agents (reply, post, plan, note), vault writer, event store, dashboard with
   approve/correct/reject.
   Done when: a request is visible live on the dashboard and its result is in the vault.
3. Evals: 300+ labeled tasks (UZ/RU/EN). Report accuracy, macro-F1, p50/p95 latency.
   The runner is resumable, so it can spread over several days of free quota.
4. Hybrid router: multilingual-e5-small embeddings (CPU) + logistic regression, LLM only
   for low-margin cases. Calibrate the classifier with temperature scaling, report ECE,
   choose the gate threshold from a risk-coverage curve.
   Targets: accuracy >= 95%, ECE <= 0.05.
5. Planner (goal -> task DAG with retries and timeouts), critic agent, sandboxed code agent
   with a test-and-fix loop, retraining from human decisions with eval regression tests.

## Rules for the coding agent
- Work on the current stage only. Show a short plan and wait for approval before coding.
- Add tests with each module and run them.
- Explain each new file in 2-3 sentences. Commit after each working step.
