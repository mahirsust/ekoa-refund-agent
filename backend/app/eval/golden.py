"""The golden dataset: questions with labelled passages, stored as JSON Lines.

Passages are exact quotes, not chunk IDs or character offsets. At evaluation time each
quote is located in its document version's normalised text (it must occur exactly once)
and becomes a character span; spans map onto chunks by overlap. Labels therefore survive
chunking changes, and people can read and edit them.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ValidationError, model_validator

from app.core.roles import Role
from app.rag.pdf_parser import ParsedDocument, parse_pdf

Category = Literal[
    "single_fact",
    "multi_hop",
    "exact_identifier",
    "paraphrase",
    "unanswerable",
    "permission_restricted",
    "superseded",
]

DocKey = tuple[str, str]  # (doc_id, version)


class Passage(BaseModel):
    doc_id: str
    version: str
    quote: str
    relevance: Literal[1, 2]  # 2 = answers it, 1 = partly


class GoldenItem(BaseModel):
    """One question.

    `must_cite` lists the doc_ids a correct answer cites. For `permission_restricted`
    items it names the document that holds the answer but that `role` may not see; the
    answer checks ignore it there, since the correct outcome is a decline.
    """

    id: str
    question: str
    role: Role
    category: Category
    reference_answer: str
    passages: list[Passage]
    must_cite: list[str]
    answerable: bool
    origin: Literal["seed", "drafted"]
    reviewed: bool

    @model_validator(mode="after")
    def _passages_match_answerable(self) -> Self:
        if self.answerable and not self.passages:
            raise ValueError("answerable items need passages (at least one)")
        if not self.answerable and self.passages:
            raise ValueError("unanswerable and restricted items take no passages")
        return self


@dataclass(frozen=True)
class PassageSpan:
    doc_id: str
    version: str
    start: int
    end: int
    relevance: int


def load_golden(path: Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = GoldenItem.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
        if item.id in seen:
            raise ValueError(f"{path.name} line {n}: duplicate id {item.id}")
        seen.add(item.id)
        items.append(item)
    return items


def load_corpus(paths: Iterable[Path]) -> dict[DocKey, ParsedDocument]:
    docs: dict[DocKey, ParsedDocument] = {}
    for path in sorted(paths):
        doc = parse_pdf(path.read_bytes())
        docs[(doc.meta.doc_id, doc.meta.version)] = doc
    return docs


def resolve_passages(item: GoldenItem, docs: Mapping[DocKey, ParsedDocument]) -> list[PassageSpan]:
    spans: list[PassageSpan] = []
    for p in item.passages:
        doc = docs.get((p.doc_id, p.version))
        if doc is None:
            raise ValueError(f"{item.id}: no document {p.doc_id} {p.version} in the corpus")
        count = doc.text.count(p.quote)
        if count == 0:
            raise ValueError(f"{item.id}: quote not found in {p.doc_id} {p.version}: {p.quote!r}")
        if count > 1:
            raise ValueError(
                f"{item.id}: quote occurs {count} times in {p.doc_id} {p.version}: {p.quote!r}"
            )
        start = doc.text.index(p.quote)
        spans.append(PassageSpan(p.doc_id, p.version, start, start + len(p.quote), p.relevance))
    return spans
