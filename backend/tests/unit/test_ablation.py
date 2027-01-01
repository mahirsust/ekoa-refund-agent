import pytest

from app.eval.report import Latency, MetricSet, RunConfig, RunInputs, RunReport, Summary
from app.eval.run import ablation_table
from app.rag.models import RetrievalMode

pytestmark = pytest.mark.unit


def _report(mode: RetrievalMode, recall5: float, latency: Latency | None) -> RunReport:
    overall = MetricSet(
        n=30, hit={5: 1.0}, precision={5: 0.4}, recall={5: recall5}, ndcg={5: 0.83}, mrr=0.84
    )
    return RunReport(
        run_id="20270101T120000Z",
        created_at="2027-01-01T12:00:00+00:00",
        config=RunConfig(
            embed_model="bge-m3",
            chat_model=None,
            retrieval=mode,
            prefetch_limit=20,
            k_values=[3, 5, 10],
            collection="c",
        ),  # fmt: skip
        inputs=RunInputs(golden_sha256="0" * 64, corpus_sha256={}),
        summary=Summary(
            overall=overall,
            by_category={},
            acl_leaks=0,
            stale_hits=0,
            answers=None,
            latency=latency,
        ),  # fmt: skip
        items=[],
    )


def test_ablation_table_rows() -> None:
    table = ablation_table(
        [
            _report("dense", 0.5, Latency(p50_ms=80.0, p95_ms=120.4)),
            _report("rrf_rerank", 0.93, None),
        ]
    )

    assert table.splitlines() == [
        "| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | p95 latency (ms) |",
        "| --- | --- | --- | --- | --- | --- |",
        "| Dense only | 50% | 40% | 0.84 | 0.83 | 120 |",
        "| Hybrid + rerank | 93% | 40% | 0.84 | 0.83 | n/a |",
    ]
