from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_ingest
from app.main import create_app
from app.rag.chunking import chunk_document
from app.rag.ingest import IngestResult

MINI = (Path(__file__).parent.parent / "fixtures" / "mini_policy.md").read_text(encoding="utf-8")
MAX_BYTES = 1024 * 1024


class FakeIngest:
    """Runs the real chunker (so bad front matter still raises) but never touches Qdrant."""

    def __init__(self) -> None:
        self.received: list[str] = []

    def __call__(self, markdown: str) -> IngestResult:
        self.received.append(markdown)
        chunks = chunk_document(markdown)
        return IngestResult(
            doc_id=chunks[0].doc_id, version=chunks[0].version, chunks_indexed=len(chunks)
        )


@pytest.fixture
def ingest() -> FakeIngest:
    return FakeIngest()


@pytest.fixture
def app(ingest: FakeIngest) -> FastAPI:
    app = create_app()
    app.dependency_overrides[get_ingest] = lambda: ingest
    return app


def _auth(client: TestClient, username: str) -> dict[str, str]:
    token = client.post("/api/auth/login", json={"username": username}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _upload(
    client: TestClient, name: str, content: bytes, headers: dict[str, str] | None = None
) -> int:
    response = client.post(
        "/api/documents", files={"file": (name, content, "text/markdown")}, headers=headers or {}
    )
    return response.status_code


@pytest.mark.parametrize("username", ["employee", "support_agent", "finance_manager"])
def test_upload_requires_admin(app: FastAPI, ingest: FakeIngest, username: str) -> None:
    client = TestClient(app)

    assert _upload(client, "p.md", MINI.encode(), _auth(client, username)) == 403
    assert ingest.received == []


def test_upload_without_token_401(app: FastAPI) -> None:
    assert _upload(TestClient(app), "p.md", MINI.encode()) == 401


@pytest.mark.parametrize("username", ["employee", "support_agent", "finance_manager"])
def test_list_requires_admin(app: FastAPI, username: str) -> None:
    client = TestClient(app)

    assert client.get("/api/documents", headers=_auth(client, username)).status_code == 403


def test_admin_uploads_markdown(app: FastAPI, ingest: FakeIngest) -> None:
    client = TestClient(app)

    response = client.post(
        "/api/documents",
        files={"file": ("mini_policy.md", MINI.encode(), "text/markdown")},
        headers=_auth(client, "admin"),
    )

    assert response.status_code == 201
    assert response.json() == {"doc_id": "refund-policy", "version": "v3", "chunks_indexed": 3}
    assert ingest.received == [MINI]


def test_upload_rejects_bad_files(app: FastAPI, ingest: FakeIngest) -> None:
    client = TestClient(app)
    admin = _auth(client, "admin")

    assert _upload(client, "policy.pdf", MINI.encode(), admin) == 415
    assert _upload(client, "big.md", b"x" * (MAX_BYTES + 1), admin) == 413
    response = client.post(
        "/api/documents",
        files={"file": ("bare.md", b"## no front matter\n", "text/markdown")},
        headers=admin,
    )
    assert response.status_code == 400
    assert "front matter" in response.json()["detail"]
    assert _upload(client, "binary.md", b"\xff\xfe\x00bad", admin) == 400


def test_upload_accepts_exactly_max_size(app: FastAPI) -> None:
    client = TestClient(app)
    padded = MINI.encode() + b" " * (MAX_BYTES - len(MINI.encode()))

    assert _upload(client, "p.MD", padded, _auth(client, "admin")) == 201
