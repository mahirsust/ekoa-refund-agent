from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.llm.fake import FakeEmbedder
from app.rag.ingest import ingest_markdown
from app.rag.retriever import hybrid_search

FIXTURES = Path(__file__).parent.parent / "fixtures"

pytestmark = pytest.mark.integration


@pytest.fixture
def indexed(qdrant: QdrantClient, collection: str) -> str:
    """Index all three fixtures. FakeEmbedder makes dense vectors random, so BM25 carries
    the signal in these tests."""
    embedder = FakeEmbedder()
    for name in ("mini_policy.md", "finance_only.md", "mini_policy_v2_superseded.md"):
        ingest_markdown(qdrant, collection, embedder, (FIXTURES / name).read_text("utf-8"))
    return collection


def _search(client: QdrantClient, collection: str, query: str, role: str, k: int = 5):  # type: ignore[no-untyped-def]
    return hybrid_search(client, collection, FakeEmbedder(), query, role, k=k)


def test_exact_clause_id_found(qdrant: QdrantClient, indexed: str) -> None:
    results = _search(qdrant, indexed, "§3.4", "employee")

    assert results[0].chunk.clause_id == "§3.4"


def test_role_filter_blocks_restricted(qdrant: QdrantClient, indexed: str) -> None:
    as_employee = _search(qdrant, indexed, "chargeback reconciliation", "employee")
    as_finance = _search(qdrant, indexed, "chargeback reconciliation", "finance_manager")

    assert all(r.chunk.doc_id != "finance-controls-test" for r in as_employee)
    assert as_finance[0].chunk.doc_id == "finance-controls-test"


def test_superseded_hidden(qdrant: QdrantClient, indexed: str) -> None:
    results = _search(qdrant, indexed, "legacy grace period 45 days", "employee")

    assert results, "current chunks still come back"
    assert all(r.chunk.is_current for r in results)
    assert all(r.chunk.version == "v3" for r in results)


def test_missing_collection_returns_nothing(qdrant: QdrantClient, collection: str) -> None:
    """Before anything is indexed, a question gets no sources (and so the decline copy),
    not a 500."""
    assert not qdrant.collection_exists(collection)

    assert _search(qdrant, collection, "refund", "employee") == []


def test_returns_at_most_k(qdrant: QdrantClient, indexed: str) -> None:
    assert len(_search(qdrant, indexed, "refund", "admin", k=2)) <= 2
