# Enterprise Knowledge & Operations Agent (EKOA): Policy-grounded refund agent

[![CI](https://github.com/mahirsust/ekoa-refund-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mahirsust/ekoa-refund-agent/actions/workflows/ci.yml)

The Enterprise Knowledge & Operations Agent (EKOA) answers refund-policy questions from company documents and turns refund requests into policy-checked, human-approved ERP actions.

> **Status:** slice 1 is done: cited answers to policy questions, filtered by role, with Admin upload. Slice 2 adds the evaluation: six policy PDFs, a 42-question golden set, retrieval metrics and an Admin Evaluation page. See [Milestones](#milestones) for what comes next.

## Stack

FastAPI · LangGraph · Qdrant · Postgres · Ollama (`bge-m3` embeddings) · MCP · React + TypeScript (Vite) · Ragas · Langfuse Cloud · Docker Compose · GitHub Actions

## Milestones

The project is planned as eight milestones, each ending in something you can demo. Evaluation is in place from milestone 2, so every later change is measured.

The work is built in vertical slices. Each slice delivers one feature end to end, so it touches several milestones at once. Slice 1 (cited answers with roles) and slice 2 (evaluation over a PDF corpus) are done.

| # | Milestone | Planned scope | Status |
|---|---|---|---|
| 1 | Skeleton | `docker compose up` starts every service, with health checks and CI | Partly done. Compose runs Qdrant, and the API has `/api/health`. The other services and CI are still to come. |
| 2 | RAG core and evaluation | Ingestion, hybrid retrieval, answers with citations, golden dataset v0, retrieval metrics | Done. Ingestion of PDFs, hybrid retrieval (dense plus BM25, fused with RRF) and cited answers work. Golden dataset v0 (42 items, including the [seed cases](eval/datasets/seed-cases.md)) and retrieval metrics run with one command; see [Run the evaluation](#run-the-evaluation). Judged answer metrics come in milestone 4. |
| 3 | Auth and permissions | JWT, role filters in Qdrant, an access-leak test in CI | Partly done. JWT login for four demo roles and role filters inside retrieval work, with tests. The leak test in CI is still to come. |
| 4 | Retrieval quality | Reranker, generation metrics, ablation run | Not started, but the baseline is now measured: see [Run the evaluation](#run-the-evaluation). The [known limits](#known-limits) below belong here. |
| 5 | Actions back end | Mock ERP, MCP server, policy engine with unit tests | Not started. Refund requests get a "not available yet" reply. |
| 6 | Agent | LangGraph workflow, approval pause and resume, idempotency, audit log | Started. A LangGraph graph sends each message to a policy answer or the refund-request reply. Approvals, idempotency and the audit log are still to come. |
| 7 | Frontend | React + TypeScript, built alongside milestones 2–6: Ask page first, then Approvals, Audit and Evaluation | Partly done. Login, the Ask page with clickable citations and page numbers, the Admin Documents page and the Admin Evaluation page work. The Approvals and Audit pages are still to come. |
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

# Index the six sample policy PDFs (each PDF says which roles may see it)
uv run python -m app.rag.ingest --reset data/sample_docs/*.pdf
# PowerShell does not expand the glob; use this instead:
# uv run python -m app.rag.ingest --reset (Get-ChildItem data/sample_docs/*.pdf).FullName

# API on http://127.0.0.1:8000
uv run uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000

# App on http://localhost:5173 (it proxies /api to 127.0.0.1:8000)
npm --prefix frontend run dev
```

`--reset` deletes the collection before indexing. **Upgrading from the Markdown corpus?** Re-run ingest with `--reset` so the old Markdown chunks are gone.

Open http://localhost:5173 and sign in as **Admin**. On the Documents page you can upload a policy document: a PDF of up to 5 MB with a text layer (scanned PDFs are not supported yet). The PDF's document properties say what it is and who may see it: `Title`, plus `/EkoaDocId`, `/EkoaVersion`, `/EkoaEffectiveDate`, `/EkoaIsCurrent`, `/EkoaAllowedRoles` and `/EkoaDepartment`. A PDF without them is rejected with a message naming the missing ones. Try `data/sample_docs/returns-and-shipping-v1.pdf`.

The sample PDFs are generated from [`backend/app/corpus/content.py`](backend/app/corpus/content.py), and the build is reproducible byte for byte. To regenerate them:

```bash
uv run python -m app.corpus.build
```

> **Demo login only.** Signing in means picking one of four fixed demo users (Employee, Support agent, Finance manager, Admin). There is no password. Don't expose this build beyond your own machine.

Each browser tab keeps its own session, so you can sign in as Employee in one tab and Finance manager in another to compare answers.

### Things to try

All timings are end to end, measured on a laptop on 2026-12-15 with `qwen2.5:3b-instruct` running in Ollama.

| Signed in as | Question | What you get | Time |
|---|---|---|---|
| Employee | Do I need a photo for a damaged item? | An answer citing §3.4 Evidence | 8.9 s (first question, model loading) |
| Employee | How long do I have to request a refund? | 30 days, citing §2.1 of Refund Policy v3, p. 1 | 4 s (measured 2026-12-31) |
| Employee | What's our crypto refund policy? | "I couldn't find this in the documents you have access to." | 6.0 s |
| Employee | Create a refund for order 1234 | "Refund actions aren't available yet…" | 0.8 s |
| Employee | How large is the monthly write-off reserve? | The decline message: that answer is in a finance-only document | 4.4 s |
| Finance manager | How large is the monthly write-off reserve? | $18,500, citing §1.1 of Finance Refund Controls | 5.7 s |
| Admin | Open the Evaluation page | The latest evaluation run: headline numbers, results by category, and each failure with what was expected and what was retrieved | instant |

If Ollama or Qdrant is not running, questions return "ollama is unavailable" or "qdrant is unavailable" instead of an answer.

### Known limits

- **The small model declines questions it has the answer for.** In the baseline, 4 answerable questions were declined even though the clause that answers them was in the top 5 sources: `mh-001`, `id-001`, `su-001` and `su-006` in [`golden.jsonl`](eval/datasets/golden.jsonl). For example, "Is the refund window 14 days?" (`su-001`) is declined with §2.1 ranked first. Questions that test a claim seem hardest for it. Until milestone 4 addresses this, ask what the policy says rather than whether a claim is true.
- **Everyday words can miss the policy's own terms.** "What is the return policy of a product?" (`pa-001`) is a retrieval miss: Refund Policy §2.1, the clause that answers it, is not in the top 5 (recall@5 33%), and only a partly relevant clause from Returns and Shipping is. The model then declines. "What is the refund policy for a product?" is answered. The policy talks about refunds and a refund window, not returns. Until milestone 4, phrase questions in the policy's terms.
- **Clause numbers are shared across documents.** "What does clause §2.1 say?" now retrieves §2.1 of Returns and Shipping first, because several documents have a §2.1; the model then declines (`id-001`).
- **One restricted question was answered.** As Employee, "Does store credit count toward refund approval levels?" (`pr-004`) got an answer from the Refund Policy instead of the decline message. Nothing leaked: the answer cites only documents an Employee may see. The golden item may need review, since the Refund Policy does mention store credit and approval limits.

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

## Run the evaluation

The evaluation measures how well retrieval finds the clauses that answer each question in the golden set, [`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl). It needs Qdrant and Ollama running, as above.

```bash
uv run python -m app.eval.run             # retrieval only
uv run python -m app.eval.run --answers   # also asks the model each question; about 4 minutes on a laptop CPU
```

Each run rebuilds its own collection (`ekoa_chunks_eval`) from the six PDFs in `data/sample_docs/`, so it never touches the documents you indexed for the app. It writes a JSON report to `eval/reports/<run id>.json` with the configuration, the file hashes of the golden set and the PDFs, and every question's retrieved sources. It prints the headline numbers and the IDs of the failed questions. `--k 3,5,10` sets the cut-offs; `--golden` and `--corpus` point at other files.

Without `--answers`, only retrieval is measured. With it, the run also checks whether the model declined the questions it should decline, and whether it cited the documents it should cite.

Admins can browse every report on the Evaluation page.

### Continuous integration

Every pull request to `main`, and every push to it, runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml): the backend tests against a real Qdrant (with the fake model), ruff, mypy, and the frontend lint, tests and build. It then installs Ollama, pulls `bge-m3` and runs the evaluation with the **retrieval gate**:

```bash
uv run python -m app.eval.run --gate eval/gate.json
```

The gate fails the run if any question retrieves a document its role may not see, if any retired version comes back, or if hit@5 falls below 95% or recall@5 below 88%. The thresholds in [`eval/gate.json`](eval/gate.json) sit just under the baseline below, so small differences between machines don't fail it but losing a question's answering clause does. The report is attached to the run as an artifact. Answers and judged scores are not part of CI: they need the chat model and take minutes to hours.

### Baseline

Run `20261231T191517Z`, with `bge-m3` embeddings, `qwen2.5:3b-instruct` answers, hybrid retrieval fused with RRF, and 20 candidates per search.

| Questions | Answerable | Hit@5 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| Single fact | 6 | 100% | 100% | 1.00 | 1.00 |
| Multi-hop | 6 | 100% | 92% | 0.70 | 0.72 |
| Exact identifier | 6 | 100% | 100% | 0.79 | 0.83 |
| Paraphrase | 6 | 100% | 72% | 0.81 | 0.70 |
| Superseded version | 6 | 100% | 100% | 0.92 | 0.91 |
| Unanswerable | 0 of 6 | — | — | — | — |
| Permission-restricted | 0 of 6 | — | — | — | — |
| **All** | **30 of 42** | **100%** | **93%** | **0.84** | **0.83** |

- **Access and versions:** 0 ACL leaks (no question retrieved a document its role may not see) and 0 stale hits (no retired version retrieved).
- **Answers:** 92% of the questions that should be declined were declined (11 of 12), 17% of the answerable questions were wrongly declined (5 of 30), and 96% of answers cited the documents they should.
- **Failures:** 6 questions failed: `mh-001`, `id-001`, `pa-001`, `pr-004`, `su-001` and `su-006`. For four of them (`mh-001`, `id-001`, `su-001`, `su-006`) the answering clause was in the top 5 and the model declined anyway. `pa-001` is a retrieval miss: hit@5 counts it because a partly relevant clause was found, but the clause that answers it was not. `pr-004` was answered when it should have been declined. See [Known limits](#known-limits).

Retrieval is strong on this small corpus, apart from paraphrases (recall@5 72%); most failures are the model declining answers it was given. Results vary a little between runs: the model's answers are not fully repeatable, and equal scores can swap places in the ranking. An earlier run on the same documents had 8 failures (`su-004` and `su-005` were also declined) and a multi-hop MRR of 0.62.

**Golden set status:** 42 items, 6 per category, 5 of them [from live use](eval/datasets/seed-cases.md). 0 of 42 have been reviewed by a person yet (`reviewed: false`), so treat the numbers as a first baseline, not a verdict.

### Retrieval ablation

The same golden set, run through five retrieval setups on 2027-01-01 (`uv run python -m app.eval.run --retrieval all`, reports `20270101T204158Z` to `20270101T204202Z`). Latency is the time to retrieve for one question (embedding the question, Qdrant, and reranking where used) on a laptop CPU.

| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | p95 latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Dense only | 94% | 28% | 0.92 | 0.89 | 149 |
| BM25 only | 83% | 23% | 0.74 | 0.72 | 49 |
| Hybrid (RRF) | 93% | 27% | 0.83 | 0.82 | 176 |
| Hybrid (DBSF) | 89% | 26% | 0.83 | 0.82 | 164 |
| Hybrid + rerank | 96% | 29% | 0.86 | 0.86 | 4,543 |

Recall@5 by question type:

| Configuration | Single fact | Multi-hop | Exact identifier | Paraphrase | Superseded version |
| --- | --- | --- | --- | --- | --- |
| Dense only | 100% | 94% | 100% | 78% | 100% |
| BM25 only | 100% | 58% | 100% | 64% | 92% |
| Hybrid (RRF) | 100% | 92% | 100% | 72% | 100% |
| Hybrid (DBSF) | 100% | 92% | 100% | 64% | 92% |
| Hybrid + rerank | 100% | 92% | 100% | 94% | 92% |

- **The reranker fixes paraphrases:** recall@5 rises from 72% to 94%, and `pa-001`'s answering clause (Refund Policy §2.1) now reaches the top 5. It costs about 3.7 s per question (median 3.9 s against 0.13 s), and superseded-version recall drops from 100% to 92%.
- **Dense search alone beats the hybrid on this corpus:** better MRR (0.92 against 0.83) and nDCG, and slightly better recall. BM25 adds little here: dense search alone already finds every exact clause number (recall@5 100%).
- **BM25 alone** is the fastest and the weakest, especially on multi-hop questions (58%).
- All five setups had 0 ACL leaks and 0 stale hits. The golden set is still unreviewed (see above), and 30 answerable questions is a small sample: one question moves recall@5 by about 3 points.

**The app keeps Hybrid (RRF) as its default.** The reranker was to become the default only if it beat RRF on recall@5 and MRR, lowered no question type's recall@5, and added no more than about 3 s per question. It wins on recall and MRR, but adds about 4 s (p95) and lowers superseded-version recall. To try it, set `RETRIEVAL_MODE=rrf_rerank` in `.env`; the model (`BAAI/bge-reranker-v2-m3-int8`, about 0.6 GB) downloads on the first reranked question.
