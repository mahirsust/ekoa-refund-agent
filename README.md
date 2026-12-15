# Enterprise Knowledge & Operations Agent (EKOA): Policy-grounded refund agent

The Enterprise Knowledge & Operations Agent (EKOA) answers refund-policy questions from company documents and turns refund requests into policy-checked, human-approved ERP actions.

> **Status:** design phase. Implementation follows the build order in [`docs/design.md`](docs/design.md).

## Documentation

| Document | Contents |
|---|---|
| [`docs/design.md`](docs/design.md) | Full design: retrieval, chunking, LLM layer, evaluation, observability, guardrails, isolation, UI, testing, repo structure, build order |
| [`docs/architecture-workflows.md`](docs/architecture-workflows.md) | System architecture and the Q&A, refund, ingestion and evaluation workflows (Mermaid diagrams) |
| [`docs/architecture-decisions.md`](docs/architecture-decisions.md) | 22 architecture decision records, one per component |

## Stack

FastAPI · LangGraph · Qdrant · Postgres · Ollama (`bge-m3` embeddings) · MCP · React + TypeScript (Vite) · Ragas · Langfuse Cloud · Docker Compose · GitHub Actions
