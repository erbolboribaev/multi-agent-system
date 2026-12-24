# TODO

## Current State
- **Stages 1–2 (Done)**: Structured router, deterministic gate, SQLite-cached Groq/Gemini LLM client with fallback, CLI, four draft-only agents (`reply`, `post`, `plan`, `note`), append-only SQLite event store, non-overwriting Obsidian vault writer, loopback FastAPI server, and live dashboard (`static/dashboard.html`).
- **Stage 3 (In Progress)**: Resumable eval runner (`evals/run.py`) and 30 human-reviewed tasks (`evals/tasks.jsonl`: 10 UZ, 10 RU, 10 EN).
- **Tests**: `99 passed` (`FakeLLMClient` / `httpx.MockTransport`, no real API calls).

## How to Run
- **Tests**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Evals**:
  ```powershell
  .\.venv\Scripts\python.exe -m evals.run --dry-run
  .\.venv\Scripts\python.exe -m evals.run --provider groq --max-requests-per-run 30 --min-interval-seconds 5
  .\.venv\Scripts\python.exe -m evals.run --report-only --results evals/results.jsonl
  ```
- **Server** (loopback only, `http://127.0.0.1:8000`):
  ```powershell
  .\.venv\Scripts\python.exe -m app.main
  ```

## Remaining Work (Stages 3–5)
- **Stage 3 (Evals)**: Expand `evals/tasks.jsonl` from 30 to 300+ human-reviewed tasks (UZ/RU/EN) and run/report accuracy, macro-F1, and p50/p95 latency.
- **Stage 4 (Hybrid Router & Calibration)**: Add `multilingual-e5-small` (CPU) + logistic regression with LLM fallback for low-margin cases; calibrate with temperature scaling, report ECE, and pick the gate threshold from a risk-coverage curve (targets: accuracy >= 95%, ECE <= 0.05).
- **Stage 5 (Orchestration & Self-Improvement)**: Add DAG planner (with retries and timeouts), critic agent, sandboxed code agent with test-and-fix loop, and retraining from human decisions with eval regression tests.

## Rules
- Never read or print `.env`.
- Never push without asking.
- Work on the current stage only; show a short plan and wait for approval before coding.
- Add tests with each module and run them (tests must use fake/mocked LLM clients, never real APIs).
- Commit after each working step.

## Later
- Polish the 3D agent graph (visual design, animations, labels).
