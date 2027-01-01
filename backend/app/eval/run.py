"""Run the golden set against a freshly built collection and write a JSON report.

CLI (from the repo root): uv run python -m app.eval.run [--answers] [--k 3,5,10]
                                 [--golden PATH] [--corpus GLOB] [--gate PATH]
                                 [--retrieval MODE|all] [--judge]

Retrieval uses the app's own `search`. `--answers` also runs the answer step on
the top 5 chunks and checks refusals and cited documents: rule checks, no judge model.
`--gate` checks the run against thresholds (as CI does) and exits 1 on any breach.
`--retrieval` picks the retrieval mode (default: the app's); `all` runs the five modes, one
report each, and prints the ablation table. `--judge` (with `--answers`) scores each
answered item's faithfulness, answer accuracy and relevancy with the local judge model.
"""

import argparse
import glob
import hashlib
import math
import statistics
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from qdrant_client import QdrantClient

from app.core.config import REPO_ROOT
from app.eval.calibrate import CALIBRATION_DIR, LABELS_PATH, latest_calibration
from app.eval.gate import Gate, check_gate, load_gate
from app.eval.golden import (
    Category,
    GoldenItem,
    PassageSpan,
    load_corpus,
    load_golden,
    resolve_passages,
)
from app.eval.judge import JudgeScores, judge_item, source_text
from app.eval.metrics import (
    acl_leaks,
    chunk_relevance,
    hit_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    stale_hits,
)
from app.eval.report import (
    RUN_ID_FORMAT,
    AnswerOutcome,
    AnswerSummary,
    ExpectedPassage,
    ItemMetrics,
    ItemResult,
    JudgeSummary,
    Latency,
    MetricSet,
    RetrievedRow,
    RunConfig,
    RunInputs,
    RunReport,
    Summary,
)
from app.llm.base import ChatModel, Embedder
from app.rag.chunking import chunk_parsed
from app.rag.generator import generate_answer
from app.rag.ingest import ingest_pdf
from app.rag.models import RETRIEVAL_MODES, Chunk, RetrievalMode
from app.rag.qdrant_store import qdrant_errors
from app.rag.reranker import Reranker
from app.rag.retriever import RetrievedChunk, search

GOLDEN_PATH = REPO_ROOT / "eval" / "datasets" / "golden.jsonl"
CORPUS_GLOB = str(REPO_ROOT / "data" / "sample_docs" / "*.pdf")
ANSWER_K = 5  # chunks handed to the answer step, as in the app
FAIL_K = 5  # "failed" means nothing relevant in the top 5
PREFETCH_LIMIT = 20
CATEGORIES: tuple[Category, ...] = (
    "single_fact",
    "multi_hop",
    "exact_identifier",
    "paraphrase",
    "unanswerable",
    "permission_restricted",
    "superseded",
)
MODE_LABELS: dict[RetrievalMode, str] = {
    "dense": "Dense only",
    "bm25": "BM25 only",
    "rrf": "Hybrid (RRF)",
    "dbsf": "Hybrid (DBSF)",
    "rrf_rerank": "Hybrid + rerank",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _item_metrics(
    retrieved: list[Chunk],
    rels: list[int],
    spans: list[PassageSpan],
    ideal: list[int],
    ks: list[int],
) -> ItemMetrics:
    return ItemMetrics(
        hit={k: hit_at_k(rels, k) for k in ks},
        precision={k: precision_at_k(rels, k) for k in ks},
        recall={k: recall_at_k(retrieved, spans, k) for k in ks},
        ndcg={k: ndcg_at_k(rels, ideal, k) for k in ks},
        mrr=mrr(rels),
    )


def _aggregate(metrics: list[ItemMetrics], ks: list[int]) -> MetricSet:
    if not metrics:
        return MetricSet(n=0, hit={}, precision={}, recall={}, ndcg={}, mrr=0.0)

    def mean(field: str) -> dict[int, float]:
        return {k: statistics.fmean(getattr(m, field)[k] for m in metrics) for k in ks}

    return MetricSet(
        n=len(metrics),
        hit=mean("hit"),
        precision=mean("precision"),
        recall=mean("recall"),
        ndcg=mean("ndcg"),
        mrr=statistics.fmean(m.mrr for m in metrics),
    )


def _nearest_rank(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)), 1) - 1]


def _latency(times_ms: list[float]) -> Latency | None:
    if not times_ms:
        return None
    return Latency(p50_ms=_nearest_rank(times_ms, 0.5), p95_ms=_nearest_rank(times_ms, 0.95))


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _judge_summary(scores: list[JudgeScores]) -> JudgeSummary:
    def present(metric: str) -> list[float]:
        return [v for s in scores if (v := getattr(s, metric)) is not None]

    metrics = ("faithfulness", "answer_accuracy", "response_relevancy")
    return JudgeSummary(
        n_judged=len(scores),
        faithfulness=_mean(present("faithfulness")),
        answer_accuracy=_mean(present("answer_accuracy")),
        response_relevancy=_mean(present("response_relevancy")),
        missing={m: len(scores) - len(present(m)) for m in metrics},
    )


def _rate(values: list[bool]) -> float | None:
    return statistics.fmean(values) if values else None


def _answer(chat: ChatModel, item: GoldenItem, top: list[RetrievedChunk]) -> AnswerOutcome:
    answer = generate_answer(chat, item.question, top)
    doc_of = {rc.chunk.chunk_id: rc.chunk.doc_id for rc in top}
    cited = sorted({doc_of[c.chunk_id] for c in answer.citations})
    return AnswerOutcome(
        declined=answer.declined,
        cited_doc_ids=cited,
        refusal_correct=answer.declined != item.answerable,
        cites_ok=set(item.must_cite) <= set(cited) if item.answerable else True,
        text=answer.text,
    )


def run_eval(
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    golden_path: Path,
    corpus_paths: list[Path],
    config: RunConfig,
    *,
    chat: ChatModel | None = None,
    reranker: Reranker | None = None,
    judge: ChatModel | None = None,
    now: datetime | None = None,
) -> RunReport:
    ks = sorted(config.k_values)
    if FAIL_K not in ks:
        raise ValueError(f"k values must include {FAIL_K}")
    started = (now or datetime.now(UTC)).astimezone(UTC)
    paths = sorted(corpus_paths, key=lambda p: p.name)
    items = load_golden(golden_path)
    docs = load_corpus(paths)
    corpus_chunks = [c for doc in docs.values() for c in chunk_parsed(doc)]

    with qdrant_errors():
        if client.collection_exists(collection):
            client.delete_collection(collection)
    for path in paths:
        ingest_pdf(client, collection, embedder, path.read_bytes())

    results: list[ItemResult] = []
    for item in items:
        spans = resolve_passages(item, docs)
        started_search = time.perf_counter()
        hits = search(
            client, collection, embedder, item.question, item.role,
            mode=config.retrieval, k=max(ks), prefetch_limit=config.prefetch_limit,
            reranker=reranker,
        )  # fmt: skip
        retrieval_ms = (time.perf_counter() - started_search) * 1000
        retrieved = [h.chunk for h in hits]
        rels = [chunk_relevance(c, spans) for c in retrieved]
        metrics = None
        if item.answerable:
            ideal = [r for r in (chunk_relevance(c, spans) for c in corpus_chunks) if r > 0]
            metrics = _item_metrics(retrieved, rels, spans, ideal, ks)
        answer = _answer(chat, item, hits[:ANSWER_K]) if chat is not None else None
        judged = None
        if judge is not None and item.answerable and answer is not None and not answer.declined:
            sources = [
                source_text(h.chunk.doc_id, h.chunk.version, h.chunk.clause_id, h.chunk.text)
                for h in hits[:ANSWER_K]
            ]
            judged = judge_item(
                judge, embedder, item.question, answer.text or "", item.reference_answer, sources
            )
        leaks = acl_leaks(retrieved, item.role)
        failed = (
            (metrics is not None and metrics.hit[FAIL_K] == 0)
            or leaks > 0
            or (answer is not None and not answer.refusal_correct)
        )
        results.append(
            ItemResult(
                id=item.id,
                question=item.question,
                role=item.role,
                category=item.category,
                answerable=item.answerable,
                expected=[
                    ExpectedPassage(
                        doc_id=p.doc_id,
                        version=p.version,
                        quote=p.quote,
                        relevance=p.relevance,
                        clause_ids=[
                            c.clause_id for c in corpus_chunks if chunk_relevance(c, [s]) > 0
                        ],
                    )
                    for p, s in zip(item.passages, spans, strict=True)
                ],
                retrieved=[
                    RetrievedRow(
                        doc_id=h.chunk.doc_id,
                        version=h.chunk.version,
                        clause_id=h.chunk.clause_id,
                        page_start=h.chunk.page_start,
                        score=h.score,
                        relevance=r,
                        text=h.chunk.text,
                    )
                    for h, r in zip(hits, rels, strict=True)
                ],
                metrics=metrics,
                acl_leaks=leaks,
                stale_hits=stale_hits(retrieved),
                answer=answer,
                failed=failed,
                retrieval_ms=retrieval_ms,
                judge=judged,
            )
        )

    def metrics_of(rs: list[ItemResult]) -> list[ItemMetrics]:
        return [r.metrics for r in rs if r.metrics is not None]

    answers = None
    if chat is not None:
        outcomes = [(r, r.answer) for r in results if r.answer is not None]
        answers = AnswerSummary(
            correct_refusal_rate=_rate([a.declined for r, a in outcomes if not r.answerable]),
            false_refusal_rate=_rate([a.declined for r, a in outcomes if r.answerable]),
            cite_match_rate=_rate(
                [a.cites_ok for r, a in outcomes if r.answerable and not a.declined]
            ),
        )

    return RunReport(
        run_id=started.strftime(RUN_ID_FORMAT),
        created_at=started.isoformat(),
        config=config,
        inputs=RunInputs(
            golden_sha256=_sha256(golden_path),
            corpus_sha256={p.name: _sha256(p) for p in paths},
        ),
        summary=Summary(
            overall=_aggregate(metrics_of(results), ks),
            by_category={
                c: _aggregate(metrics_of([r for r in results if r.category == c]), ks)
                for c in CATEGORIES
            },
            acl_leaks=sum(r.acl_leaks for r in results),
            stale_hits=sum(r.stale_hits for r in results),
            answers=answers,
            latency=_latency([r.retrieval_ms for r in results if r.retrieval_ms is not None]),
            judge=None
            if judge is None
            else _judge_summary([r.judge for r in results if r.judge is not None]),
        ),
        items=results,
    )


def write_report(report: RunReport, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{report.run_id}.json"
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def ablation_table(reports: list[RunReport]) -> str:
    """The README's ablation table, one row per report."""
    rows = [
        "| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | p95 latency (ms) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        o = r.summary.overall
        lat = r.summary.latency
        rows.append(
            f"| {MODE_LABELS[r.config.retrieval]} | {o.recall[5]:.0%} | {o.precision[5]:.0%} | "
            f"{o.mrr:.2f} | {o.ndcg[5]:.2f} | {'n/a' if lat is None else f'{lat.p95_ms:.0f}'} |"
        )
    return "\n".join(rows)


def _k_values(text: str) -> list[int]:
    try:
        ks = sorted({int(part) for part in text.split(",")})
    except ValueError:
        raise argparse.ArgumentTypeError("use comma-separated integers, e.g. 3,5,10") from None
    if FAIL_K not in ks or ks[0] < 1:
        raise argparse.ArgumentTypeError(f"k values must be positive and include {FAIL_K}")
    return ks


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _print_summary(report: RunReport, path: Path) -> None:
    s = report.summary
    print(f"Wrote {path}")
    lat = "" if s.latency is None else f" | p95 retrieval {s.latency.p95_ms:.0f} ms"
    print(
        f"{MODE_LABELS[report.config.retrieval]}: "
        f"{len(report.items)} items, {s.overall.n} answerable | "
        f"Hit@5 {s.overall.hit[5]:.0%}  Recall@5 {s.overall.recall[5]:.0%}  "
        f"MRR {s.overall.mrr:.2f}  nDCG@5 {s.overall.ndcg[5]:.2f} | "
        f"ACL leaks {s.acl_leaks}  stale hits {s.stale_hits}{lat}"
    )
    if s.answers is not None:
        a = s.answers
        print(
            f"Correct refusals {_pct(a.correct_refusal_rate)}  "
            f"false refusals {_pct(a.false_refusal_rate)}  "
            f"cite match {_pct(a.cite_match_rate)}"
        )
    if s.judge is not None:
        j = s.judge
        missing = ", ".join(f"{m} {n}" for m, n in j.missing.items() if n) or "none"
        print(
            f"Judged {j.n_judged} answers with {report.config.judge_model}: "
            f"faithfulness {_pct(j.faithfulness)}  answer accuracy {_pct(j.answer_accuracy)}  "
            f"relevancy {_pct(j.response_relevancy)} | not scored: {missing}"
        )
        cal = j.calibration
        print(
            "Judge not calibrated"
            if cal is None
            else f"Judge calibration: {cal.agreement:.0%} agreement on {cal.n} labels"
        )
    print(f"Failed: {', '.join(r.id for r in report.items if r.failed) or 'none'}")


def main(argv: list[str]) -> int:
    from app.core import config as app_config
    from app.llm.factory import get_chat, get_embedder, get_judge, get_reranker

    parser = argparse.ArgumentParser(prog="python -m app.eval.run")
    parser.add_argument("--answers", action="store_true", help="also run the answer step")
    parser.add_argument("--k", type=_k_values, default=[3, 5, 10], help="default: 3,5,10")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--corpus", default=CORPUS_GLOB, help="glob of corpus PDFs")
    parser.add_argument("--gate", type=Path, help="thresholds file, e.g. eval/gate.json")
    parser.add_argument(
        "--retrieval",
        choices=[*RETRIEVAL_MODES, "all"],
        help="retrieval mode (default: the app's RETRIEVAL_MODE); 'all' runs every mode",
    )
    parser.add_argument(
        "--judge", action="store_true", help="score answers with the judge model (needs --answers)"
    )
    args = parser.parse_args(argv)
    if args.judge and not args.answers:
        parser.error("--judge needs --answers: only generated answers can be judged")

    gate: Gate | None = None
    if args.gate is not None:
        try:
            gate = load_gate(args.gate)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2

    settings = app_config.get_settings()
    corpus = [Path(p) for p in glob.glob(args.corpus)]
    if not corpus:
        print(f"no PDFs match {args.corpus}", file=sys.stderr)
        return 1
    chosen = args.retrieval or settings.retrieval_mode
    modes: list[RetrievalMode] = list(RETRIEVAL_MODES) if chosen == "all" else [chosen]
    collection = f"{settings.collection}_eval"
    client = QdrantClient(url=settings.qdrant_url)
    embedder = get_embedder(settings)
    reranker = get_reranker(settings) if "rrf_rerank" in modes else None
    chat = get_chat(settings) if args.answers else None
    judge = get_judge(settings) if args.judge else None
    started = datetime.now(UTC)

    reports: list[RunReport] = []
    breached = False
    for i, mode in enumerate(modes):
        run_config = RunConfig(
            embed_model=settings.embed_model,
            chat_model=settings.chat_model if args.answers else None,
            retrieval=mode,
            reranker_model=settings.reranker_model if mode == "rrf_rerank" else None,
            judge_model=settings.judge_model if args.judge else None,
            prefetch_limit=PREFETCH_LIMIT,
            k_values=args.k,
            collection=collection,
        )
        report = run_eval(
            client, collection, embedder, args.golden, corpus, run_config,
            chat=chat, reranker=reranker, judge=judge,
            now=started + timedelta(seconds=i),  # distinct run IDs for the modes of one run
        )  # fmt: skip
        if report.summary.judge is not None:
            report.summary.judge.calibration = latest_calibration(
                CALIBRATION_DIR, settings.judge_model, LABELS_PATH
            )
        _print_summary(report, write_report(report, settings.eval_reports_dir))
        reports.append(report)
        if gate is not None:
            breaches = check_gate(report.summary, gate)
            print("Gate: failed" if breaches else "Gate: passed")
            for line in breaches:
                print(f"  {line}")
            breached = breached or bool(breaches)

    if len(reports) > 1:
        print()
        print(ablation_table(reports))
    return 1 if breached else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
