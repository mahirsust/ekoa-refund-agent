import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.eval.calibrate import (
    LabelItem,
    export_labels,
    latest_calibration,
    read_labels,
    score_labels,
    write_calibration,
)
from app.eval.judge import JudgeScores
from app.eval.report import (
    AnswerOutcome,
    CalibrationSummary,
    MetricSet,
    RetrievedRow,
    RunConfig,
    RunInputs,
    RunReport,
    Summary,
)
from app.llm.fake import FakeChat

pytestmark = pytest.mark.unit

NOW = datetime(2027, 1, 2, 9, 30, tzinfo=UTC)
TRICKY = "Refunds above $5,000.00 need a director under §2.1 “final approval” [1]."


def _row(text: str) -> RetrievedRow:
    return RetrievedRow(
        doc_id="refund-policy", version="v3", clause_id="§2.1", page_start=1, score=0.5,
        relevance=2, text=text,
    )  # fmt: skip


def _item(
    item_id: str, *, answerable: bool = True, declined: bool = False, text: str = "A [1]."
) -> dict[str, object]:
    return {
        "id": item_id,
        "question": f"Question {item_id}?",
        "role": "employee",
        "category": "single_fact",
        "answerable": answerable,
        "expected": [],
        "retrieved": [_row(f"source for {item_id}").model_dump()],
        "metrics": None,
        "acl_leaks": 0,
        "stale_hits": 0,
        "answer": AnswerOutcome(
            declined=declined,
            cited_doc_ids=[],
            refusal_correct=True,
            cites_ok=True,
            text=None if declined else text,
        ).model_dump(),  # fmt: skip
        "failed": False,
        "judge": None
        if declined or not answerable
        else JudgeScores(
            faithfulness=1.0, statements=[], answer_accuracy=1.0, response_relevancy=0.9
        ).model_dump(),
    }


def _report(*items: dict[str, object]) -> RunReport:
    overall = MetricSet(
        n=1, hit={5: 1.0}, precision={5: 1.0}, recall={5: 1.0}, ndcg={5: 1.0}, mrr=1.0
    )
    return RunReport.model_validate(
        {
            "run_id": "20270102T090000Z",
            "created_at": "2027-01-02T09:00:00+00:00",
            "config": RunConfig(
                embed_model="bge-m3",
                chat_model="qwen2.5:3b-instruct",
                judge_model="llama3.1:8b",
                prefetch_limit=20,
                k_values=[3, 5, 10],
                collection="c",
            ).model_dump(),  # fmt: skip
            "inputs": RunInputs(golden_sha256="0" * 64, corpus_sha256={}).model_dump(),
            "summary": Summary(
                overall=overall, by_category={}, acl_leaks=0, stale_hits=0, answers=None
            ).model_dump(),
            "items": list(items),
        }
    )


def _write_labels(path: Path, labels: list[bool | None]) -> None:
    rows = [
        LabelItem(id=f"x-{n}", question="Q?", sources=["S"], answer="A [1].", faithful=f)
        for n, f in enumerate(labels)
    ]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


def _verdict(faithful: bool) -> str:
    return json.dumps({"statements": [{"statement": "s", "supported": faithful}]})


def test_export_writes_answered_items(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    report = _report(
        _item("a"), _item("b", declined=True), _item("c", answerable=False), _item("d")
    )

    assert export_labels(report, path) == 2
    rows = read_labels(path)
    assert [r.id for r in rows] == ["a", "d"]
    assert all(r.faithful is None for r in rows)
    assert rows[0].sources == ["refund-policy v3 §2.1\nsource for a"]
    assert rows[0].answer == "A [1]."


def test_export_refuses_to_overwrite_labels(tmp_path: Path) -> None:
    path = tmp_path / "judge-labels.jsonl"
    _write_labels(path, [True, None])

    with pytest.raises(FileExistsError, match="judge-labels.jsonl"):
        export_labels(_report(_item("a")), path)
    assert export_labels(_report(_item("a")), path, force=True) == 1
    assert [r.id for r in read_labels(path)] == ["a"]


def test_export_replaces_an_unlabelled_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    _write_labels(path, [None, None])

    assert export_labels(_report(_item("a")), path) == 1


def test_labels_roundtrip_utf8(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    export_labels(_report(_item("a", text=TRICKY)), path)

    assert read_labels(path)[0].answer == TRICKY
    assert TRICKY in path.read_text(encoding="utf-8")  # stored as text, not \\u escapes


def test_score_agreement_and_disagreements(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    _write_labels(path, [True, True, False, False])
    judge = FakeChat([_verdict(True), _verdict(False), _verdict(True), _verdict(False)])

    result = score_labels(judge, "llama3.1:8b", path, now=NOW)

    assert result.n == 4
    assert result.agreement == 0.5
    assert result.judge_yes_human_no == 1
    assert result.judge_no_human_yes == 1
    assert result.judge_missing == 0
    assert result.judge_model == "llama3.1:8b"
    assert len(result.labels_sha256) == 64


def test_score_skips_unlabelled(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    _write_labels(path, [True, None, False])
    judge = FakeChat([_verdict(True), _verdict(False)])

    result = score_labels(judge, "llama3.1:8b", path, now=NOW)

    assert result.n == 2
    assert result.agreement == 1.0
    assert len(judge.calls) == 2


def test_score_counts_judge_failures_as_missing(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    _write_labels(path, [True, True])
    judge = FakeChat([_verdict(True), "bad", "bad"])

    result = score_labels(judge, "llama3.1:8b", path, now=NOW)

    assert result.judge_missing == 1
    assert result.agreement == 1.0  # over the one the judge scored


def test_score_with_no_labels_errors(tmp_path: Path) -> None:
    path = tmp_path / "judge-labels.jsonl"
    _write_labels(path, [None, None])

    with pytest.raises(ValueError, match="judge-labels.jsonl"):
        score_labels(FakeChat([]), "llama3.1:8b", path, now=NOW)


def _summary(model: str, sha: str, created_at: str) -> CalibrationSummary:
    return CalibrationSummary(
        created_at=created_at, judge_model=model, labels_sha256=sha, n=30, agreement=0.8,
        judge_yes_human_no=3, judge_no_human_yes=3, judge_missing=0,
    )  # fmt: skip


def test_latest_calibration_matches_model_and_labels(tmp_path: Path) -> None:
    import hashlib

    labels = tmp_path / "labels.jsonl"
    _write_labels(labels, [True])
    sha = hashlib.sha256(labels.read_bytes()).hexdigest()
    cal = tmp_path / "calibration"
    write_calibration(_summary("llama3.1:8b", sha, "2027-01-02T09:00:00+00:00"), cal)
    write_calibration(_summary("other:7b", sha, "2027-01-03T09:00:00+00:00"), cal)
    write_calibration(_summary("llama3.1:8b", "f" * 64, "2027-01-04T09:00:00+00:00"), cal)

    found = latest_calibration(cal, "llama3.1:8b", labels)
    assert found is not None
    assert found.created_at == "2027-01-02T09:00:00+00:00"

    _write_labels(labels, [False])  # labels changed: the old calibration no longer applies
    assert latest_calibration(cal, "llama3.1:8b", labels) is None


def test_latest_calibration_without_labels_or_dir(tmp_path: Path) -> None:
    assert latest_calibration(tmp_path / "none", "llama3.1:8b", tmp_path / "none.jsonl") is None
