import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_ingest
from app.corpus.writer import render_pdf
from app.main import create_app
from app.rag.chunking import chunk_parsed
from app.rag.ingest import IngestResult
from app.rag.pdf_parser import parse_pdf
from tests.fixtures.policies import MINI, pdf

MAX_BYTES = 5 * 1024 * 1024


class FakeIngest:
    """Runs the real parser and chunker (so bad PDFs still raise) but never touches Qdrant."""

    def __init__(self) -> None:
        self.received: list[bytes] = []

    def __call__(self, data: bytes) -> IngestResult:
        self.received.append(data)
        chunks = chunk_parsed(parse_pdf(data))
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
        "/api/documents", files={"file": (name, content, "application/pdf")}, headers=headers or {}
    )
    return response.status_code


@pytest.mark.parametrize("username", ["employee", "support_agent", "finance_manager"])
def test_upload_requires_admin(app: FastAPI, ingest: FakeIngest, username: str) -> None:
    client = TestClient(app)

    assert _upload(client, "p.pdf", pdf(MINI), _auth(client, username)) == 403
    assert ingest.received == []


def test_upload_without_token_401(app: FastAPI) -> None:
    assert _upload(TestClient(app), "p.pdf", pdf(MINI)) == 401


@pytest.mark.parametrize("username", ["employee", "support_agent", "finance_manager"])
def test_list_requires_admin(app: FastAPI, username: str) -> None:
    client = TestClient(app)

    assert client.get("/api/documents", headers=_auth(client, username)).status_code == 403


def test_admin_uploads_pdf(app: FastAPI, ingest: FakeIngest) -> None:
    client = TestClient(app)

    response = client.post(
        "/api/documents",
        files={"file": ("mini.pdf", pdf(MINI), "application/pdf")},
        headers=_auth(client, "admin"),
    )

    assert response.status_code == 201
    assert response.json() == {"doc_id": "refund-policy", "version": "v3", "chunks_indexed": 3}
    assert ingest.received == [pdf(MINI)]


def test_upload_rejects_non_pdf(app: FastAPI, ingest: FakeIngest) -> None:
    client = TestClient(app)
    admin = _auth(client, "admin")

    response = client.post(
        "/api/documents",
        files={"file": ("policy.md", pdf(MINI), "text/markdown")},
        headers=admin,
    )
    assert response.status_code == 415  # wrong name
    assert response.json()["detail"] == "Only PDF files can be uploaded"
    assert _upload(client, "policy.pdf", b"## markdown", admin) == 415  # wrong bytes
    assert ingest.received == []


def test_upload_too_large_413(app: FastAPI, ingest: FakeIngest) -> None:
    client = TestClient(app)

    response = client.post(
        "/api/documents",
        files={"file": ("big.pdf", b"%PDF-" + b"x" * MAX_BYTES, "application/pdf")},
        headers=_auth(client, "admin"),
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "File is larger than 5 MB"
    assert ingest.received == []


def test_upload_pdf_without_properties_400(app: FastAPI) -> None:
    client = TestClient(app)
    data = render_pdf(MINI, properties={"/EkoaDocId": None})

    response = client.post(
        "/api/documents",
        files={"file": ("p.pdf", data, "application/pdf")},
        headers=_auth(client, "admin"),
    )

    assert response.status_code == 400
    assert "EkoaDocId" in response.json()["detail"]


def test_upload_corrupt_pdf_400(app: FastAPI) -> None:
    client = TestClient(app)

    assert _upload(client, "p.pdf", b"%PDF-1.4\nnot really", _auth(client, "admin")) == 400


def test_upload_accepts_uppercase_extension(app: FastAPI) -> None:
    client = TestClient(app)

    assert _upload(client, "P.PDF", pdf(MINI), _auth(client, "admin")) == 201
