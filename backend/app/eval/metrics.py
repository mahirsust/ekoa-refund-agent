"""Retrieval metrics as plain functions: deterministic, no judge model.

`rels` is the graded relevance of each retrieved chunk in rank order (0, 1 or 2); a
chunk counts as relevant when its relevance is at least 1.
"""

import math

from app.eval.golden import PassageSpan
from app.rag.models import Chunk


def _overlaps(chunk: Chunk, span: PassageSpan) -> bool:
    return (
        chunk.doc_id == span.doc_id
        and chunk.version == span.version
        and chunk.char_start < span.end
        and span.start < chunk.char_end
    )


def chunk_relevance(chunk: Chunk, spans: list[PassageSpan]) -> int:
    """Highest relevance among the golden spans this chunk overlaps; 0 if none."""
    return max((s.relevance for s in spans if _overlaps(chunk, s)), default=0)


def covered(chunks: list[Chunk], spans: list[PassageSpan]) -> int:
    """How many spans at least one chunk overlaps."""
    return sum(1 for s in spans if any(_overlaps(c, s) for c in chunks))


def hit_at_k(rels: list[int], k: int) -> float:
    return 1.0 if any(r >= 1 for r in rels[:k]) else 0.0


def precision_at_k(rels: list[int], k: int) -> float:
    return sum(1 for r in rels[:k] if r >= 1) / k


def recall_at_k(chunks: list[Chunk], spans: list[PassageSpan], k: int) -> float:
    if not spans:
        return 0.0
    return covered(chunks[:k], spans) / len(spans)


def mrr(rels: list[int]) -> float:
    """Reciprocal rank of the first relevant chunk (pass the top 10); 0 if none."""
    return next((1 / rank for rank, r in enumerate(rels, start=1) if r >= 1), 0.0)


def _dcg(gains: list[int]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(rels: list[int], ideal: list[int], k: int) -> float:
    """nDCG with graded gains; `ideal` is the relevance of every relevant chunk in the
    corpus, so the ideal ranking puts those first."""
    idcg = _dcg(sorted(ideal, reverse=True)[:k])
    if idcg == 0:
        return 0.0
    return _dcg(rels[:k]) / idcg


def acl_leaks(chunks: list[Chunk], role: str) -> int:
    """Retrieved chunks the role may not see. Must always be 0."""
    return sum(1 for c in chunks if role not in c.allowed_roles)


def stale_hits(chunks: list[Chunk]) -> int:
    """Retrieved chunks from a superseded document version."""
    return sum(1 for c in chunks if not c.is_current)
