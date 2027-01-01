import pytest
from qdrant_client import QdrantClient

from app.llm.fake import FakeEmbedder, FakeReranker
from app.rag.ingest import ingest_pdf
from app.rag.models import RETRIEVAL_MODES, RetrievalMode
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


ALL_MODES: list[RetrievalMode] = list(RETRIEVAL_MODES)


class _NoEmbedder(FakeEmbedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("bm25 mode must not embed the query")


@pytest.mark.parametrize("mode", ALL_MODES)
def test_mode_blocks_restricted(qdrant: QdrantClient, indexed: str, mode: RetrievalMode) -> None:
    query = "chargeback reconciliation"
    as_employee = search(
        qdrant, indexed, FakeEmbedder(), query, "employee", mode=mode, k=20, reranker=FakeReranker()
    )
    as_finance = search(
        qdrant,
        indexed,
        FakeEmbedder(),
        query,
        "finance_manager",
        mode=mode,
        k=20,
        reranker=FakeReranker(),
    )

    # The query does reach the finance-only document, so it is the filter that blocks it.
    assert any(r.chunk.doc_id == "finance-controls-test" for r in as_finance)
    assert all("employee" in r.chunk.allowed_roles for r in as_employee)
    assert all(r.chunk.doc_id != "finance-controls-test" for r in as_employee)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_mode_hides_superseded(qdrant: QdrantClient, indexed: str, mode: RetrievalMode) -> None:
    results = search(
        qdrant,
        indexed,
        FakeEmbedder(),
        "legacy grace period 45 days",
        "employee",
        mode=mode,
        reranker=FakeReranker(),
    )

    assert results
    assert all(r.chunk.is_current for r in results)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_mode_returns_at_most_k(qdrant: QdrantClient, indexed: str, mode: RetrievalMode) -> None:
    assert (
        len(
            search(
                qdrant,
                indexed,
                FakeEmbedder(),
                "refund",
                "admin",
                mode=mode,
                k=2,
                reranker=FakeReranker(),
            )
        )
        <= 2
    )


def test_bm25_mode_finds_exact_clause_id(qdrant: QdrantClient, indexed: str) -> None:
    results = search(qdrant, indexed, FakeEmbedder(), "§3.4", "employee", mode="bm25")

    assert results[0].chunk.clause_id == "§3.4"


def test_bm25_mode_does_not_embed(qdrant: QdrantClient, indexed: str) -> None:
    assert search(qdrant, indexed, _NoEmbedder(), "refund", "employee", mode="bm25")


class _Prefers34(FakeReranker):
    def rerank(self, query: str, texts: list[str]) -> list[float]:
        super().rerank(query, texts)
        return [100.0 if "§3.4" in t else 0.0 for t in texts]


def test_rerank_reorders_fused_candidates(qdrant: QdrantClient, indexed: str) -> None:
    r = _Prefers34()
    results = search(
        qdrant, indexed, FakeEmbedder(), "refund", "employee", mode="rrf_rerank", k=3, reranker=r
    )

    assert results[0].chunk.clause_id == "§3.4"
    assert results[0].score == 100.0
    ((query, texts),) = r.calls
    assert query == "refund"
    assert 0 < len(texts) <= 20
    assert all(t.split("\n")[0].find("(effective ") > 0 for t in texts)  # header, then text


def test_rerank_with_no_candidates_skips_model(qdrant: QdrantClient, collection: str) -> None:
    r = FakeReranker()

    assert (
        search(
            qdrant, collection, FakeEmbedder(), "refund", "employee", mode="rrf_rerank", reranker=r
        )
        == []
    )
    assert r.calls == []


def test_rerank_without_reranker_errors(qdrant: QdrantClient, indexed: str) -> None:
    with pytest.raises(ValueError, match="reranker"):
        search(qdrant, indexed, FakeEmbedder(), "refund", "employee", mode="rrf_rerank")
