from pathlib import Path

import pytest

from app.core.config import REPO_ROOT
from app.eval.gate import Gate, check_gate, load_gate
from app.eval.report import MetricSet, Summary

pytestmark = pytest.mark.unit

GATE = Gate(acl_leaks_max=0, stale_hits_max=0, hit_at_5_min=0.95, recall_at_5_min=0.88)


def summary(*, hit5: float, recall5: float, leaks: int, stale: int) -> Summary:
    overall = MetricSet(
        n=10, hit={5: hit5}, precision={5: 0.5}, recall={5: recall5}, ndcg={5: 0.8}, mrr=0.8
    )
    return Summary(overall=overall, by_category={}, acl_leaks=leaks, stale_hits=stale, answers=None)


def test_passing_summary_has_no_breaches() -> None:
    assert check_gate(summary(hit5=1.0, recall5=0.93, leaks=0, stale=0), GATE) == []


def test_each_breach_is_one_line() -> None:
    lines = check_gate(summary(hit5=0.90, recall5=0.86, leaks=1, stale=2), GATE)
    assert lines == [
        "hit@5 0.90 < 0.95",
        "recall@5 0.86 < 0.88",
        "acl leaks 1 > 0",
        "stale hits 2 > 0",
    ]


def test_boundary_values_pass() -> None:
    assert check_gate(summary(hit5=0.95, recall5=0.88, leaks=0, stale=0), GATE) == []


def test_gate_file_rejects_unknown_and_missing_keys(tmp_path: Path) -> None:
    bad = tmp_path / "gate.json"
    bad.write_text(
        '{"acl_leaks_max": 0, "stale_hits_max": 0, "hit_at_5_min": 0.95, "recal_at_5_min": 0.88}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="gate.json"):
        load_gate(bad)


def test_gate_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nope.json"):
        load_gate(tmp_path / "nope.json")


def test_committed_gate_file_loads() -> None:
    assert load_gate(REPO_ROOT / "eval" / "gate.json") == GATE
