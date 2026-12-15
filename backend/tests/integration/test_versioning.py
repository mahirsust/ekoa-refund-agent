from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.core.config import get_settings
from app.llm.fake import FakeEmbedder
from app.main import create_app
from app.rag.ingest import ingest_markdown
from app.rag.retriever import hybrid_search

MINI = (Path(__file__).parent.parent / "fixtures" / "mini_policy.md").read_text(encoding="utf-8")
MINI_V2 = MINI.replace("version: v3", "version: v2")

pytestmark = pytest.mark.integration


def _list_documents(collection: str) -> list[dict[str, object]]:
    app = create_app()
    settings = get_settings().model_copy(update={"collection": collection})
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)
    token = client.post("/api/auth/login", json={"username": "admin"}).json()["access_token"]
    response = client.get("/api/documents", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    docs: list[dict[str, object]] = response.json()
    return docs


def test_new_version_retires_old(qdrant: QdrantClient, collection: str) -> None:
    embedder = FakeEmbedder()
    ingest_markdown(qdrant, collection, embedder, MINI_V2)

    ingest_markdown(qdrant, collection, embedder, MINI)

    results = hybrid_search(qdrant, collection, embedder, "photo of the damage", "employee")
    assert results
    assert {r.chunk.version for r in results} == {"v3"}
    docs = {(d["doc_id"], d["version"]): d for d in _list_documents(collection)}
    assert docs[("refund-policy", "v2")]["is_current"] is False
    assert docs[("refund-policy", "v3")]["is_current"] is True
    assert docs[("refund-policy", "v3")]["chunk_count"] == 3
    assert docs[("refund-policy", "v3")]["title"] == "Refund Policy"


def test_noncurrent_upload_does_not_retire(qdrant: QdrantClient, collection: str) -> None:
    embedder = FakeEmbedder()
    ingest_markdown(qdrant, collection, embedder, MINI)

    ingest_markdown(
        qdrant, collection, embedder, MINI_V2.replace("is_current: true", "is_current: false")
    )

    docs = {(d["doc_id"], d["version"]): d for d in _list_documents(collection)}
    assert docs[("refund-policy", "v3")]["is_current"] is True
    assert docs[("refund-policy", "v2")]["is_current"] is False


def test_list_empty_collection(collection: str) -> None:
    assert _list_documents(collection) == []
