"""The evaluation report: written by the runner, served by the API.

JSON keys are the field names; `dict[int, float]` keys (k values) serialise as strings.
"""

from typing import Self

from pydantic import BaseModel

from app.eval.judge import JudgeScores
from app.rag.models import RetrievalMode

RUN_ID_PATTERN = r"^\d{8}T\d{6}Z$"
RUN_ID_FORMAT = "%Y%m%dT%H%M%SZ"


class RunConfig(BaseModel):
    """Defaults describe reports written before these fields existed (hybrid RRF, no
    reranker, no judge); their old `fusion` key is ignored."""

    embed_model: str
    chat_model: str | None
    retrieval: RetrievalMode = "rrf"
    reranker_model: str | None = None
    judge_model: str | None = None
    prefetch_limit: int
    k_values: list[int]
    collection: str


class RunInputs(BaseModel):
    golden_sha256: str
    corpus_sha256: dict[str, str]  # filename -> sha256


class MetricSet(BaseModel):
    n: int  # answerable items averaged
    hit: dict[int, float]
    precision: dict[int, float]
    recall: dict[int, float]
    ndcg: dict[int, float]
    mrr: float


class AnswerSummary(BaseModel):
    correct_refusal_rate: float | None  # declined, over items that should be declined
    false_refusal_rate: float | None  # declined, over answerable items
    cite_match_rate: float | None  # cites must_cite, over answered answerable items


class Latency(BaseModel):
    """Retrieval time per question: query embedding, Qdrant and reranking."""

    p50_ms: float
    p95_ms: float


class CalibrationSummary(BaseModel):
    """How often the judge's faithfulness verdict matches the user's hand labels. The judge
    calls an answer faithful when every statement is supported (faithfulness 1.0)."""

    created_at: str
    judge_model: str
    labels_sha256: str
    n: int  # labelled answers
    agreement: float  # over labelled answers the judge scored
    judge_yes_human_no: int
    judge_no_human_yes: int
    judge_missing: int  # labelled answers the judge could not score


class JudgeSummary(BaseModel):
    n_judged: int  # answerable items that were answered
    faithfulness: float | None  # means over the items that have the score
    answer_accuracy: float | None
    response_relevancy: float | None
    missing: dict[str, int]  # per metric: judged items the judge could not score
    calibration: CalibrationSummary | None = None


class Summary(BaseModel):
    overall: MetricSet
    by_category: dict[str, MetricSet]
    acl_leaks: int
    stale_hits: int
    answers: AnswerSummary | None
    latency: Latency | None = None
    judge: JudgeSummary | None = None


class RetrievedRow(BaseModel):
    doc_id: str
    version: str
    clause_id: str
    page_start: int
    score: float
    relevance: int
    text: str


class ExpectedPassage(BaseModel):
    doc_id: str
    version: str
    quote: str
    relevance: int
    clause_ids: list[str]  # clauses whose chunks the quote overlaps


class ItemMetrics(BaseModel):
    hit: dict[int, float]
    precision: dict[int, float]
    recall: dict[int, float]
    ndcg: dict[int, float]
    mrr: float


class AnswerOutcome(BaseModel):
    declined: bool
    cited_doc_ids: list[str]
    refusal_correct: bool
    cites_ok: bool
    text: str | None = None  # the answer as generated; None in reports from before it was kept


class ItemResult(BaseModel):
    id: str
    question: str
    role: str
    category: str
    answerable: bool
    expected: list[ExpectedPassage]
    retrieved: list[RetrievedRow]
    metrics: ItemMetrics | None  # None for unanswerable and permission_restricted items
    acl_leaks: int
    stale_hits: int
    answer: AnswerOutcome | None
    failed: bool
    retrieval_ms: float | None = None
    judge: JudgeScores | None = None


class RunReport(BaseModel):
    run_id: str
    created_at: str
    config: RunConfig
    inputs: RunInputs
    summary: Summary
    items: list[ItemResult]


class RunSummary(BaseModel):
    """One row of the run list."""

    run_id: str
    created_at: str
    n_items: int
    retrieval: str
    hit_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    acl_leaks: int
    has_answers: bool
    has_judge: bool = False

    @classmethod
    def of(cls, report: RunReport) -> Self:
        overall = report.summary.overall
        return cls(
            run_id=report.run_id,
            created_at=report.created_at,
            n_items=len(report.items),
            retrieval=report.config.retrieval,
            hit_at_5=overall.hit.get(5, 0.0),
            recall_at_5=overall.recall.get(5, 0.0),
            mrr=overall.mrr,
            ndcg_at_5=overall.ndcg.get(5, 0.0),
            acl_leaks=report.summary.acl_leaks,
            has_answers=report.summary.answers is not None,
            has_judge=report.summary.judge is not None,
        )
