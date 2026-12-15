# Enterprise Knowledge & Operations Agent (EKOA): Policy-grounded refund agent

The Enterprise Knowledge & Operations Agent (EKOA) answers refund-policy questions from company documents and turns refund requests into policy-checked, human-approved ERP actions.

> **Status:** slice 1 is done: cited answers to policy questions, filtered by role, with Admin upload. See [Milestones](#milestones) for what comes next.

## Stack

FastAPI · LangGraph · Qdrant · Postgres · Ollama (`bge-m3` embeddings) · MCP · React + TypeScript (Vite) · Ragas · Langfuse Cloud · Docker Compose · GitHub Actions

## Milestones

The project is planned as eight milestones, each ending in something you can demo. Evaluation is in place from milestone 2, so every later change is measured.

The work is built in vertical slices. Each slice delivers one feature end to end, so it touches several milestones at once. Slice 1 (cited answers with roles) is done.

| # | Milestone | Planned scope | Status |
|---|---|---|---|
| 1 | Skeleton | `docker compose up` starts every service, with health checks and CI | Partly done. Compose runs Qdrant, and the API has `/api/health`. The other services and CI are still to come. |
| 2 | RAG core and evaluation | Ingestion, hybrid retrieval, answers with citations, golden dataset v0, retrieval metrics | Partly done. Ingestion, hybrid retrieval (dense plus BM25, fused with RRF) and cited answers work. The golden dataset and metrics are not started; the first [seed cases](eval/datasets/seed-cases.md) are recorded. |
| 3 | Auth and permissions | JWT, role filters in Qdrant, an access-leak test in CI | Partly done. JWT login for four demo roles and role filters inside retrieval work, with tests. The leak test in CI is still to come. |
| 4 | Retrieval quality | Reranker, generation metrics, ablation run | Not started. The [known limit](#known-limits) below belongs here. |
| 5 | Actions back end | Mock ERP, MCP server, policy engine with unit tests | Not started. Refund requests get a "not available yet" reply. |
| 6 | Agent | LangGraph workflow, approval pause and resume, idempotency, audit log | Started. A LangGraph graph sends each message to a policy answer or the refund-request reply. Approvals, idempotency and the audit log are still to come. |
| 7 | Frontend | React + TypeScript, built alongside milestones 2–6: Ask page first, then Approvals, Audit and Evaluation | Partly done. Login, the Ask page with clickable citations, and the Admin Documents page work. The Approvals, Audit and Evaluation pages are still to come. |
| 8 | Polish | README with architecture diagram and results, architecture decision records, recorded demo video | Not started. This README covers how to run slice 1. |

## Run slice 1

Slice 1 answers refund-policy questions with clickable clause citations. Each answer draws only on documents the signed-in role may see. When the documents don't cover a question, the app says so instead of guessing. An Admin can upload new policy documents from the app.

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you)
- Node.js 22 or later, with npm
- Docker, to run Qdrant
- [Ollama](https://ollama.com/), installed on the host (it does not run in Docker)

### Setup, once

```bash
ollama pull qwen2.5:3b-instruct
ollama pull bge-m3

cp .env.example .env
# Set JWT_SECRET in .env to a random string of 32 or more characters:
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"

uv sync
npm --prefix frontend install
```

### Run

Each long-running command needs its own terminal.

```bash
docker compose up -d qdrant

# Index the sample refund policy (all roles can see it)
uv run python -m app.rag.ingest data/sample_docs/refund-policy-v3.md

# API on http://127.0.0.1:8000
uv run uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000

# App on http://localhost:5173 (it proxies /api to 127.0.0.1:8000)
npm --prefix frontend run dev
```

Open http://localhost:5173, sign in as **Admin**, and upload `data/sample_docs/finance-refund-controls.md` on the Documents page. Only Finance manager and Admin can see that document.

> **Demo login only.** Signing in means picking one of four fixed demo users (Employee, Support agent, Finance manager, Admin). There is no password. Don't expose this build beyond your own machine.

Each browser tab keeps its own session, so you can sign in as Employee in one tab and Finance manager in another to compare answers.

### Things to try

All timings are end to end, measured on a laptop on 2026-12-15 with `qwen2.5:3b-instruct` running in Ollama.

| Signed in as | Question | What you get | Time |
|---|---|---|---|
| Employee | Do I need a photo for a damaged item? | An answer citing §3.4 Evidence | 8.9 s (first question, model loading) |
| Employee | What does clause §2.1 say? | An answer citing §2.1 | 5.6 s |
| Employee | What's our crypto refund policy? | "I couldn't find this in the documents you have access to." | 6.0 s |
| Employee | Create a refund for order 1234 | "Refund actions aren't available yet…" | 0.8 s |
| Employee | How large is the monthly write-off reserve? | The decline message: that answer is in a finance-only document | 4.4 s |
| Finance manager | How large is the monthly write-off reserve? | $18,500, citing §1.1 of Finance Refund Controls | 5.7 s |

If Ollama or Qdrant is not running, questions return "ollama is unavailable" or "qdrant is unavailable" instead of an answer.

### Known limits

- **Everyday words can miss the policy's own terms.** For example, "What is the return policy of a product?" is declined, while "What is the refund policy for a product?" is answered. The policy talks about refunds and a refund window, not returns. The small local model is strict about this, and retrieval ranks the right clause too low. Retrieval-quality work in a later slice addresses this, measured against [`eval/datasets/seed-cases.md`](eval/datasets/seed-cases.md). Until then, phrase questions in the policy's terms.

### Tests

```bash
uv run pytest                          # all backend tests; integration tests need Qdrant on localhost:6333
uv run pytest -m "not integration"     # backend tests that need nothing running
npm --prefix frontend run test -- --run
```

Tests never call a real model: they use a fake one (`LLM_PROVIDER=fake`).

### Troubleshooting

- **Answers fail with "qdrant is unavailable":** check that Docker is running and that `docker compose ps` lists the qdrant service as running. Indexed documents are kept in a Docker volume, so they survive a restart.
- **The app reaches the wrong server on port 8000:** another program may be listening on `localhost:8000` over IPv6. The app's proxy targets `127.0.0.1` for this reason, so start uvicorn with `--host 127.0.0.1` as shown above.
