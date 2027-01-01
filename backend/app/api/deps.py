"""Per-app shared objects. They live on `app.state`, built once in `create_app`, and are
reached through dependencies so tests can swap them with `app.dependency_overrides`."""

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from qdrant_client import QdrantClient

from app.agent.graph import AgentGraph, build_graph
from app.core.config import Settings, get_settings
from app.llm.base import Embedder
from app.llm.factory import get_chat, get_embedder, get_reranker
from app.rag.ingest import IngestResult, ingest_pdf
from app.rag.retriever import RetrievedChunk, search


def init_app_state(app: FastAPI, settings: Settings) -> None:
    qdrant = QdrantClient(url=settings.qdrant_url)
    embedder = get_embedder(settings)
    reranker = get_reranker(settings)  # loads its model only if a reranked query is made

    def retrieve(question: str, role: str) -> list[RetrievedChunk]:
        return search(
            qdrant, settings.collection, embedder, question, role,
            mode=settings.retrieval_mode, reranker=reranker,
        )  # fmt: skip

    app.state.qdrant = qdrant
    app.state.embedder = embedder
    app.state.agent = build_graph(get_chat(settings), retrieve)


def get_agent(request: Request) -> AgentGraph:
    agent: AgentGraph = request.app.state.agent
    return agent


def get_qdrant(request: Request) -> QdrantClient:
    qdrant: QdrantClient = request.app.state.qdrant
    return qdrant


def get_app_embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


Ingest = Callable[[bytes], IngestResult]


def get_ingest(
    qdrant: Annotated[QdrantClient, Depends(get_qdrant)],
    embedder: Annotated[Embedder, Depends(get_app_embedder)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Ingest:
    """PDF bytes → indexed chunks in the app's collection."""

    def ingest(data: bytes) -> IngestResult:
        return ingest_pdf(qdrant, settings.collection, embedder, data)

    return ingest
