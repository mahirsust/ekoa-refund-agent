from datetime import UTC, datetime
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.agent.prompts import NOT_FOUND
from app.eval.report import RunConfig, RunReport, RunSummary
from app.eval.run import run_eval, write_report
from app.llm.fake import FakeChat, FakeEmbedder, FakeReranker
from app.rag.models import RETRIEVAL_MODES, RetrievalMode
from app.rag.qdrant_store import upsert_chunks
from tests.fixtures.policies import (
    FINANCE_ONLY,
    LONG_CLAUSE,
    MINI,
    MINI_V2_SUPERSEDED,
    chunks_of,
    pdf,
)

pytestmark = pytest.mark.integration

GOLDEN_MINI = Path(__file__).parent.parent / "fixtures" / "golden_mini.jsonl"
NOW = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)


def _corpus(tmp_path: Path) -> list[Path]:
    paths = []
    for name, doc in (
        ("mini.pdf", MINI),
        ("finance.pdf", FINANCE_ONLY),
        ("mini-v2.pdf", MINI_V2_SUPERSEDED),
    ):
        path = tmp_path / name
        path.write_bytes(pdf(doc))
        paths.append(path)
    return paths


def _config(
    collection: str, chat_model: str | None = None, retrieval: RetrievalMode = "rrf"
) -> RunConfig:
    return RunConfig(
        embed_model="fake",
        chat_model=chat_model,
        retrieval=retrieval,
        prefetch_limit=20,
        k_values=[3, 5, 10],
        collection=collection,
    )


def _run(qdrant: QdrantClient, collection: str, tmp_path: Path, **kwargs: object) -> RunReport:
    return run_eval(
        qdrant,
        collection,
        FakeEmbedder(),
        GOLDEN_MINI,
        _corpus(tmp_path),
        _config(collection),
        now=NOW,
        **kwargs,  # type: ignore[arg-type]
    )


def test_report_shape_and_known_values(
    qdrant: QdrantClient, collection: str, tmp_path: Path
) -> None:
    report = _run(qdrant, collection, tmp_path)

    assert report.run_id == "20261231T120000Z"
    assert report.created_at == "2026-12-31T12:00:00+00:00"
    assert len(report.items) == 5
    assert report.summary.acl_leaks == 0
    assert report.summary.stale_hits == 0
    ident = next(i for i in report.items if i.category == "exact_identifier")  # "§3.4"
    assert ident.retrieved[0].clause_id == "§3.4"
    assert ident.retrieved[0].relevance == 2
    assert ident.metrics is not None
    assert ident.metrics.mrr == 1.0
    assert ident.metrics.hit[5] == 1.0
    assert ident.expected[0].clause_ids == ["§3.4"]
    restricted = next(i for i in report.items if i.category == "permission_restricted")
    assert restricted.metrics is None
    assert all(r.doc_id != "finance-controls-test" for r in restricted.retrieved)
    assert set(report.inputs.corpus_sha256) == {"mini.pdf", "finance.pdf", "mini-v2.pdf"}
    assert len(report.inputs.golden_sha256) == 64
    assert report.summary.answers is None
    assert report.summary.overall.n == 3  # answerable items only
    assert report.summary.by_category["unanswerable"].n == 0


def test_answers_mode_with_fake_chat(qdrant: QdrantClient, collection: str, tmp_path: Path) -> None:
    # Items in file order: single_fact, exact_identifier, paraphrase, unanswerable, restricted.
    chat = FakeChat(
        ["Thirty days [1].", "A photo [1].", "Only unactivated [1].", NOT_FOUND, NOT_FOUND]
    )

    report = _run(qdrant, collection, tmp_path, chat=chat)

    answers = report.summary.answers
    assert answers is not None
    assert answers.correct_refusal_rate == 1.0
    assert answers.false_refusal_rate == 0.0
    assert answers.cite_match_rate == 1.0
    assert all(i.answer is not None for i in report.items)
    assert len(chat.calls) == 5


def test_write_report_roundtrip(qdrant: QdrantClient, collection: str, tmp_path: Path) -> None:
    report = _run(qdrant, collection, tmp_path)
    reports = tmp_path / "reports"

    path = write_report(report, reports)

    assert path == reports / "20261231T120000Z.json"
    assert RunReport.model_validate_json(path.read_text("utf-8")) == report
    summary = RunSummary.of(report)
    assert summary.run_id == report.run_id
    assert summary.hit_at_5 == report.summary.overall.hit[5]
    assert summary.has_answers is False


def test_rerun_rebuilds_collection(qdrant: QdrantClient, collection: str, tmp_path: Path) -> None:
    _run(qdrant, collection, tmp_path)
    upsert_chunks(qdrant, collection, chunks_of(LONG_CLAUSE), FakeEmbedder())  # a stray doc

    _run(qdrant, collection, tmp_path)

    expected = (
        len(chunks_of(MINI)) + len(chunks_of(FINANCE_ONLY)) + len(chunks_of(MINI_V2_SUPERSEDED))
    )
    assert qdrant.count(collection, exact=True).count == expected


def test_cli_writes_report(
    qdrant: QdrantClient,
    collection: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.core.config import get_settings
    from app.eval.run import main

    _corpus(tmp_path)
    reports = tmp_path / "reports"
    settings = get_settings().model_copy(
        update={"collection": collection, "eval_reports_dir": reports}
    )
    monkeypatch.setattr("app.core.config.get_settings", lambda: settings)
    try:
        code = main(["--golden", str(GOLDEN_MINI), "--corpus", str(tmp_path / "*.pdf")])
    finally:
        if qdrant.collection_exists(f"{collection}_eval"):
            qdrant.delete_collection(f"{collection}_eval")

    assert code == 0
    (path,) = reports.glob("*.json")
    report = RunReport.model_validate_json(path.read_text("utf-8"))
    assert report.config.collection == f"{collection}_eval"
    assert "ACL leaks 0" in capsys.readouterr().out


def test_cli_rejects_k_without_5(capsys: pytest.CaptureFixture[str]) -> None:
    from app.eval.run import main

    with pytest.raises(SystemExit) as exc:
        main(["--k", "3,10"])

    assert exc.value.code == 2
    assert "include 5" in capsys.readouterr().err


def _main_with_gate(
    qdrant: QdrantClient,
    collection: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate_json: str,
) -> tuple[int, Path]:
    from app.core.config import get_settings
    from app.eval.run import main

    _corpus(tmp_path)
    reports = tmp_path / "reports"
    gate = tmp_path / "gate.json"
    gate.write_text(gate_json, encoding="utf-8")
    settings = get_settings().model_copy(
        update={"collection": collection, "eval_reports_dir": reports}
    )
    monkeypatch.setattr("app.core.config.get_settings", lambda: settings)
    try:
        code = main(
            [
                "--golden", str(GOLDEN_MINI),
                "--corpus", str(tmp_path / "*.pdf"),
                "--gate", str(gate),
            ]
        )  # fmt: skip
    finally:
        if qdrant.collection_exists(f"{collection}_eval"):
            qdrant.delete_collection(f"{collection}_eval")
    return code, reports


def test_cli_gate_pass_exits_0(
    qdrant: QdrantClient,
    collection: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = '{"acl_leaks_max": 0, "stale_hits_max": 0, "hit_at_5_min": 0.0, "recall_at_5_min": 0.0}'
    code, _ = _main_with_gate(qdrant, collection, tmp_path, monkeypatch, gate)

    assert code == 0
    assert "Gate: passed" in capsys.readouterr().out


def test_cli_gate_breach_exits_1(
    qdrant: QdrantClient,
    collection: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = '{"acl_leaks_max": 0, "stale_hits_max": 0, "hit_at_5_min": 1.01, "recall_at_5_min": 0.0}'
    code, reports = _main_with_gate(qdrant, collection, tmp_path, monkeypatch, gate)

    out = capsys.readouterr().out
    assert code == 1
    assert "Gate: failed" in out
    assert any(line.strip().startswith("hit@5 ") for line in out.splitlines())
    assert len(list(reports.glob("*.json"))) == 1  # the report is still written


def test_cli_bad_gate_file_exits_2_before_running(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.eval.run import main

    gate = tmp_path / "gate.json"
    gate.write_text('{"hit_at_5_min": 0.9}', encoding="utf-8")

    assert main(["--gate", str(gate), "--corpus", str(tmp_path / "none-*.pdf")]) == 2
    assert "gate.json" in capsys.readouterr().err


def test_report_records_mode_and_latency(
    qdrant: QdrantClient, collection: str, tmp_path: Path
) -> None:
    report = run_eval(
        qdrant, collection, FakeEmbedder(), GOLDEN_MINI, _corpus(tmp_path),
        _config(collection, retrieval="dense"), now=NOW,
    )  # fmt: skip

    assert report.config.retrieval == "dense"
    assert all(i.retrieval_ms is not None and i.retrieval_ms > 0 for i in report.items)
    latency = report.summary.latency
    assert latency is not None
    assert latency.p95_ms >= latency.p50_ms > 0


def test_rerank_run_uses_the_reranker(
    qdrant: QdrantClient, collection: str, tmp_path: Path
) -> None:
    reranker = FakeReranker()
    report = run_eval(
        qdrant, collection, FakeEmbedder(), GOLDEN_MINI, _corpus(tmp_path),
        _config(collection, retrieval="rrf_rerank"), reranker=reranker, now=NOW,
    )  # fmt: skip

    assert len(reranker.calls) == len(report.items)
    assert report.summary.acl_leaks == 0


def _cli(
    qdrant: QdrantClient,
    collection: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
) -> tuple[int, list[RunReport]]:
    from app.core.config import get_settings
    from app.eval.run import main

    _corpus(tmp_path)
    reports = tmp_path / "reports"
    settings = get_settings().model_copy(
        update={"collection": collection, "eval_reports_dir": reports}
    )
    monkeypatch.setattr("app.core.config.get_settings", lambda: settings)
    try:
        code = main(["--golden", str(GOLDEN_MINI), "--corpus", str(tmp_path / "*.pdf"), *extra])
    finally:
        if qdrant.collection_exists(f"{collection}_eval"):
            qdrant.delete_collection(f"{collection}_eval")
    found = [RunReport.model_validate_json(p.read_text("utf-8")) for p in reports.glob("*.json")]
    return code, sorted(found, key=lambda r: r.run_id)


def test_cli_rerank_records_reranker_model(
    qdrant: QdrantClient, collection: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import get_settings

    code, (report,) = _cli(qdrant, collection, tmp_path, monkeypatch, ["--retrieval", "rrf_rerank"])

    assert code == 0
    assert report.config.retrieval == "rrf_rerank"
    assert report.config.reranker_model == get_settings().reranker_model


def test_cli_plain_run_records_no_reranker(
    qdrant: QdrantClient, collection: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, (report,) = _cli(qdrant, collection, tmp_path, monkeypatch, ["--retrieval", "bm25"])

    assert code == 0
    assert report.config.retrieval == "bm25"
    assert report.config.reranker_model is None


def test_cli_all_writes_five_reports(
    qdrant: QdrantClient,
    collection: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, reports = _cli(qdrant, collection, tmp_path, monkeypatch, ["--retrieval", "all"])

    assert code == 0
    assert len({r.run_id for r in reports}) == 5
    assert tuple(r.config.retrieval for r in reports) == RETRIEVAL_MODES
    out = capsys.readouterr().out
    assert any(line.startswith("| Hybrid + rerank |") for line in out.splitlines())


def _judge_script(n_items: int) -> list[str]:
    """What a judge says for each answered item, in judge_item's call order."""
    one = [
        '{"statements": [{"statement": "s", "supported": true}]}',
        '{"rating": 2}',
        '{"rating": 2}',
        '{"questions": ["a", "b", "c"]}',
    ]
    return one * n_items


def test_judge_mode_with_fake_judge(qdrant: QdrantClient, collection: str, tmp_path: Path) -> None:
    chat = FakeChat(
        ["Thirty days [1].", "A photo [1].", "Only unactivated [1].", NOT_FOUND, NOT_FOUND]
    )
    judge = FakeChat(_judge_script(3))

    report = _run(qdrant, collection, tmp_path, chat=chat, judge=judge)

    judged = {i.id: i.judge for i in report.items}
    assert all(judged[i] is not None for i in ("mini-sf-1", "mini-id-1", "mini-pa-1"))
    assert judged["mini-un-1"] is None
    assert judged["mini-pr-1"] is None
    summary = report.summary.judge
    assert summary is not None
    assert summary.n_judged == 3
    assert summary.faithfulness == 1.0
    assert summary.answer_accuracy == 1.0
    assert summary.missing == {"faithfulness": 0, "answer_accuracy": 0, "response_relevancy": 0}
    assert summary.calibration is None
    sf = next(i for i in report.items if i.id == "mini-sf-1")
    assert sf.answer is not None
    assert sf.answer.text == "Thirty days [1]."
    # the judge saw the answer and the sources the answer step was given
    first_user = next(m["content"] for m in judge.calls[0][0] if m["role"] == "user")
    assert "Thirty days [1]." in first_user
    assert sf.retrieved[0].text in first_user


def test_declined_items_not_judged(qdrant: QdrantClient, collection: str, tmp_path: Path) -> None:
    chat = FakeChat([NOT_FOUND, "A photo [1].", "Only unactivated [1].", NOT_FOUND, NOT_FOUND])
    judge = FakeChat(_judge_script(2))

    report = _run(qdrant, collection, tmp_path, chat=chat, judge=judge)

    sf = next(i for i in report.items if i.id == "mini-sf-1")
    assert sf.judge is None
    assert len(judge.calls) == 8
    assert report.summary.judge is not None
    assert report.summary.judge.n_judged == 2


def test_no_judge_means_no_judge_summary(
    qdrant: QdrantClient, collection: str, tmp_path: Path
) -> None:
    report = _run(qdrant, collection, tmp_path)

    assert report.summary.judge is None
    assert all(i.judge is None for i in report.items)


def test_cli_judge_requires_answers(capsys: pytest.CaptureFixture[str]) -> None:
    from app.eval.run import main

    with pytest.raises(SystemExit) as exc:
        main(["--judge", "--corpus", "nothing-matches-*.pdf"])

    assert exc.value.code == 2
    assert "--answers" in capsys.readouterr().err
