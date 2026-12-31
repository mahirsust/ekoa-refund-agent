import pytest

from app.eval.golden import PassageSpan
from app.eval.metrics import (
    acl_leaks,
    chunk_relevance,
    covered,
    hit_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    stale_hits,
)
from app.rag.models import Chunk

pytestmark = pytest.mark.unit

ALL = ["employee", "support_agent", "finance_manager", "admin"]


def _chunk(
    start: int,
    end: int,
    *,
    doc_id: str = "refund-policy",
    version: str = "v3",
    roles: list[str] | None = None,
    current: bool = True,
) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}-{version}-{start}",
        doc_id=doc_id,
        title="T",
        version=version,
        effective_date="2026-09-01",
        is_current=current,
        allowed_roles=roles or ALL,
        department="d",
        section_path=["§1 S", "§1.1 C"],
        clause_id="§1.1",
        char_start=start,
        char_end=end,
        page_start=1,
        page_end=1,
        chunk_type="text",
        parent_id="§1",
        header="h",
        text="t",
    )


def _span(start: int, end: int, relevance: int = 2, version: str = "v3") -> PassageSpan:
    return PassageSpan("refund-policy", version, start, end, relevance)


def test_ndcg_hand_value() -> None:
    # DCG = 0/1 + 2/log2(3) + 1/log2(4) = 1.76186; IDCG = 2/1 + 1/log2(3) = 2.63093
    assert ndcg_at_k([0, 2, 1], ideal=[2, 1], k=3) == pytest.approx(0.6697, abs=1e-4)


def test_ndcg_perfect_and_empty() -> None:
    assert ndcg_at_k([2, 1, 0], ideal=[2, 1], k=3) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0], ideal=[], k=3) == 0.0


def test_ndcg_cuts_at_k() -> None:
    # relevant chunk at rank 3 is outside k=2
    assert ndcg_at_k([0, 0, 2], ideal=[2], k=2) == 0.0


def test_mrr() -> None:
    assert mrr([0, 0, 1]) == pytest.approx(1 / 3)
    assert mrr([0, 0]) == 0.0
    assert mrr([2]) == 1.0


def test_hit_and_precision() -> None:
    assert hit_at_k([0, 0, 2], 2) == 0.0
    assert hit_at_k([0, 0, 2], 3) == 1.0
    assert precision_at_k([2, 0, 1, 0, 0], 5) == pytest.approx(0.4)
    assert precision_at_k([2], 5) == pytest.approx(0.2)  # fewer results than k still divide by k


def test_relevance_by_overlap() -> None:
    spans = [_span(100, 150, 2), _span(140, 200, 1)]

    assert chunk_relevance(_chunk(120, 160), spans) == 2  # highest overlapping relevance
    assert chunk_relevance(_chunk(160, 220), spans) == 1
    assert chunk_relevance(_chunk(120, 160, version="v2"), spans) == 0  # other version
    assert chunk_relevance(_chunk(120, 160, doc_id="other"), spans) == 0  # other document
    assert chunk_relevance(_chunk(50, 100), spans) == 0  # touching ends do not overlap
    assert chunk_relevance(_chunk(200, 260), spans) == 0


def test_recall_counts_passages_not_chunks() -> None:
    spans = [_span(0, 10), _span(500, 510)]
    chunks = [_chunk(0, 50), _chunk(5, 60), _chunk(400, 600)]

    assert covered(chunks[:2], spans) == 1
    assert recall_at_k(chunks, spans, k=2) == pytest.approx(0.5)
    assert recall_at_k(chunks, spans, k=3) == pytest.approx(1.0)
    assert recall_at_k(chunks, [], k=3) == 0.0


def test_acl_leaks_and_stale() -> None:
    finance = _chunk(0, 10, doc_id="finance", roles=["finance_manager", "admin"])
    old = _chunk(0, 10, version="v2", current=False)
    ok = _chunk(20, 30)

    assert acl_leaks([finance, ok], "employee") == 1
    assert acl_leaks([finance, ok], "finance_manager") == 0
    assert stale_hits([old, ok]) == 1
