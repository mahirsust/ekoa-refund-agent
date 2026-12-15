from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agent.graph import build_graph
from app.api.deps import get_agent
from app.core.errors import UpstreamUnavailable
from app.llm.fake import FakeChat
from app.main import create_app
from app.rag.chunking import chunk_document
from app.rag.retriever import RetrievedChunk

MINI = (Path(__file__).parent.parent / "fixtures" / "mini_policy.md").read_text(encoding="utf-8")


class StubRetrieve:
    def __init__(self, error: Exception | None = None) -> None:
        evidence = next(c for c in chunk_document(MINI) if c.clause_id == "§3.4")
        self.result = [RetrievedChunk(chunk=evidence, score=1.0)]
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def __call__(self, question: str, role: str) -> list[RetrievedChunk]:
        self.calls.append((question, role))
        if self.error is not None:
            raise self.error
        return self.result


def _app(chat: FakeChat, retrieve: StubRetrieve) -> FastAPI:
    app = create_app()
    graph = build_graph(chat, retrieve)
    app.dependency_overrides[get_agent] = lambda: graph
    return app


def _auth(client: TestClient, username: str) -> dict[str, str]:
    token = client.post("/api/auth/login", json={"username": username}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_chat_returns_cited_answer() -> None:
    chat = FakeChat(['{"intent":"question"}', "Photo needed [1]."])
    client = TestClient(_app(chat, StubRetrieve()))

    response = client.post(
        "/api/chat", json={"question": "Do I need a photo?"}, headers=_auth(client, "employee")
    )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "question"
    assert body["declined"] is False
    assert body["answer"] == "Photo needed [1]."
    assert body["citations"][0]["clause_id"] == "§3.4"
    assert body["citations"][0]["n"] == 1


def test_role_comes_from_token() -> None:
    retrieve = StubRetrieve()
    client = TestClient(_app(FakeChat(['{"intent":"question"}', "Photo [1]."]), retrieve))

    client.post(
        "/api/chat",
        json={"question": "Do I need a photo?", "role": "admin"},
        headers=_auth(client, "finance_manager"),
    )

    assert retrieve.calls == [("Do I need a photo?", "finance_manager")]


def test_question_is_stripped() -> None:
    retrieve = StubRetrieve()
    client = TestClient(_app(FakeChat(['{"intent":"question"}', "Photo [1]."]), retrieve))

    client.post("/api/chat", json={"question": "  photo?  "}, headers=_auth(client, "employee"))

    assert retrieve.calls == [("photo?", "employee")]


def test_chat_requires_auth() -> None:
    client = TestClient(_app(FakeChat([]), StubRetrieve()))

    assert client.post("/api/chat", json={"question": "q"}).status_code == 401


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_rejects_invalid_question(question: str) -> None:
    chat = FakeChat([])
    client = TestClient(_app(chat, StubRetrieve()))

    response = client.post(
        "/api/chat", json={"question": question}, headers=_auth(client, "employee")
    )

    assert response.status_code == 422
    assert chat.calls == []


def test_accepts_question_of_max_length() -> None:
    client = TestClient(_app(FakeChat(['{"intent":"question"}', "A [1]."]), StubRetrieve()))

    response = client.post(
        "/api/chat", json={"question": "x" * 2000}, headers=_auth(client, "employee")
    )

    assert response.status_code == 200


def test_upstream_down_returns_503() -> None:
    retrieve = StubRetrieve(error=UpstreamUnavailable("qdrant"))
    client = TestClient(_app(FakeChat(['{"intent":"question"}']), retrieve))

    response = client.post("/api/chat", json={"question": "q"}, headers=_auth(client, "employee"))

    assert response.status_code == 503
    assert response.json() == {"detail": "qdrant is unavailable"}
