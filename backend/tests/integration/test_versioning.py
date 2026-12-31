from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.core.config import get_settings
from app.llm.fake import FakeEmbedder
from app.main import create_app
from app.rag.ingest import ingest_pdf
from app.rag.ingest import main as ingest_main
from app.rag.retriever import hybrid_search
from tests.fixtures.policies import FINANCE_ONLY, MINI, pdf, with_meta

MINI_V2 = with_meta(MINI, version="v2")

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
    ingest_pdf(qdrant, collection, embedder, pdf(MINI_V2))

    ingest_pdf(qdrant, collection, embedder, pdf(MINI))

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
    ingest_pdf(qdrant, collection, embedder, pdf(MINI))

    ingest_pdf(qdrant, collection, embedder, pdf(with_meta(MINI, version="v2", is_current=False)))

    docs = {(d["doc_id"], d["version"]): d for d in _list_documents(collection)}
    assert docs[("refund-policy", "v3")]["is_current"] is True
    assert docs[("refund-policy", "v2")]["is_current"] is False


def test_reupload_same_version_drops_removed_clause(qdrant: QdrantClient, collection: str) -> None:
    """Re-uploading a version replaces it: a clause cut from the file must stop being
    searchable, or it would keep answering with its old allowed_roles."""
    embedder = FakeEmbedder()
    ingest_pdf(qdrant, collection, embedder, pdf(MINI))
    without_22 = MINI.model_copy(deep=True)
    window = without_22.sections[0]
    window.clauses = [c for c in window.clauses if c.number != "§2.2"]
    assert [c.number for s in without_22.sections for c in s.clauses] == ["§2.1", "§3.4"]

    result = ingest_pdf(qdrant, collection, embedder, pdf(without_22))

    results = hybrid_search(qdrant, collection, embedder, "opened software licence key", "employee")
    assert all(r.chunk.clause_id != "§2.2" for r in results)
    docs = {(d["doc_id"], d["version"]): d for d in _list_documents(collection)}
    assert docs[("refund-policy", "v3")]["chunk_count"] == result.chunks_indexed == 2


def test_list_empty_collection(collection: str) -> None:
    assert _list_documents(collection) == []


def test_cli_reset_drops_collection(
    qdrant: QdrantClient, collection: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`ingest --reset` drops the collection first: the way out for a collection built
    by the Markdown-era ingester, whose chunks have no page numbers."""
    embedder = FakeEmbedder()
    ingest_pdf(qdrant, collection, embedder, pdf(FINANCE_ONLY))
    path = tmp_path / "mini.pdf"
    path.write_bytes(pdf(MINI))
    settings = get_settings().model_copy(update={"collection": collection})
    monkeypatch.setattr("app.core.config.get_settings", lambda: settings)

    assert ingest_main(["--reset", str(path)]) == 0

    points, _ = qdrant.scroll(collection, limit=20, with_payload=True)
    assert {p.payload["doc_id"] for p in points if p.payload} == {"refund-policy"}
    assert len(points) == 3


def test_cli_reports_bad_file_and_exits_1(
    collection: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"## not a pdf")
    good = tmp_path / "mini.pdf"
    good.write_bytes(pdf(MINI))
    settings = get_settings().model_copy(update={"collection": collection})
    monkeypatch.setattr("app.core.config.get_settings", lambda: settings)

    assert ingest_main([str(bad), str(good)]) == 1

    out = capsys.readouterr()
    assert f"{bad}: File is not a PDF" in out.err
    assert "Indexed 3 chunks" in out.out
