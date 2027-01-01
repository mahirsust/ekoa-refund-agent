import pytest
from qdrant_client import QdrantClient

from app.llm.fake import FakeEmbedder
from app.rag.ingest import ingest_pdf
from app.rag.models import RetrievalMode
from app.rag.retriever import search
from tests.fixtures.policies import FINANCE_ONLY, MINI, MINI_V2_SUPERSEDED, pdf

pytestmark = pytest.mark.integration


@pytest.fixture
def indexed(qdrant: QdrantClient, collection: str) -> str:
    """Index all three fixtures. FakeEmbedder makes dense vectors random, so BM25 carries
    the signal in these tests."""
    embedder = FakeEmbedder()
    for doc in (MINI, FINANCE_ONLY, MINI_V2_SUPERSEDED):
        ingest_pdf(qdrant, collection, embedder, pdf(doc))
    return collection


def _search(client: QdrantClient, collection: str, query: str, role: str, k: int = 5):  # type: ignore[no-untyped-def]
    return search(client, collection, FakeEmbedder(), query, role, k=k)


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


FUSION_FREE_AND_FUSED: list[RetrievalMode] = ["dense", "bm25", "rrf", "dbsf"]


class _NoEmbedder(FakeEmbedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("bm25 mode must not embed the query")


@pytest.mark.parametrize("mode", FUSION_FREE_AND_FUSED)
def test_mode_blocks_restricted(qdrant: QdrantClient, indexed: str, mode: RetrievalMode) -> None:
    query = "chargeback reconciliation"
    as_employee = search(qdrant, indexed, FakeEmbedder(), query, "employee", mode=mode, k=20)
    as_finance = search(qdrant, indexed, FakeEmbedder(), query, "finance_manager", mode=mode, k=20)

    # The query does reach the finance-only document, so it is the filter that blocks it.
    assert any(r.chunk.doc_id == "finance-controls-test" for r in as_finance)
    assert all("employee" in r.chunk.allowed_roles for r in as_employee)
    assert all(r.chunk.doc_id != "finance-controls-test" for r in as_employee)


@pytest.mark.parametrize("mode", FUSION_FREE_AND_FUSED)
def test_mode_hides_superseded(qdrant: QdrantClient, indexed: str, mode: RetrievalMode) -> None:
    results = search(
        qdrant, indexed, FakeEmbedder(), "legacy grace period 45 days", "employee", mode=mode
    )

    assert results
    assert all(r.chunk.is_current for r in results)


@pytest.mark.parametrize("mode", FUSION_FREE_AND_FUSED)
def test_mode_returns_at_most_k(qdrant: QdrantClient, indexed: str, mode: RetrievalMode) -> None:
    assert len(search(qdrant, indexed, FakeEmbedder(), "refund", "admin", mode=mode, k=2)) <= 2


def test_bm25_mode_finds_exact_clause_id(qdrant: QdrantClient, indexed: str) -> None:
    results = search(qdrant, indexed, FakeEmbedder(), "§3.4", "employee", mode="bm25")

    assert results[0].chunk.clause_id == "§3.4"


def test_bm25_mode_does_not_embed(qdrant: QdrantClient, indexed: str) -> None:
    assert search(qdrant, indexed, _NoEmbedder(), "refund", "employee", mode="bm25")
