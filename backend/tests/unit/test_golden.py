import json
from collections import Counter
from pathlib import Path
from typing import Any, get_args

import pytest

from app.core.config import REPO_ROOT
from app.corpus.content import SAMPLE_DOCS
from app.eval.golden import (
    Category,
    GoldenItem,
    load_corpus,
    load_golden,
    resolve_passages,
)
from app.rag.pdf_parser import parse_pdf
from tests.fixtures.policies import FINANCE_ONLY, MINI, pdf

pytestmark = pytest.mark.unit

GOLDEN = REPO_ROOT / "eval" / "datasets" / "golden.jsonl"
GOLDEN_MINI = Path(__file__).parent.parent / "fixtures" / "golden_mini.jsonl"
FIXTURE_DOCS = {(d.meta.doc_id, d.meta.version): parse_pdf(pdf(d)) for d in (MINI, FINANCE_ONLY)}


def _item(**overrides: Any) -> GoldenItem:
    base: dict[str, Any] = {
        "id": "t-001",
        "question": "Do I need a photo?",
        "role": "employee",
        "category": "single_fact",
        "reference_answer": "Yes, within 7 days.",
        "passages": [
            {
                "doc_id": "refund-policy",
                "version": "v3",
                "quote": "require a photo of the damage taken within 7 days of delivery",
                "relevance": 2,
            }
        ],
        "must_cite": ["refund-policy"],
        "answerable": True,
        "origin": "drafted",
        "reviewed": False,
    }
    return GoldenItem.model_validate(base | overrides)


def test_resolve_exact_once() -> None:
    item = _item()

    (span,) = resolve_passages(item, FIXTURE_DOCS)

    text = FIXTURE_DOCS[("refund-policy", "v3")].text
    assert text[span.start : span.end] == item.passages[0].quote
    assert (span.doc_id, span.version, span.relevance) == ("refund-policy", "v3", 2)


def test_resolve_missing_quote_raises() -> None:
    item = _item(
        passages=[{"doc_id": "refund-policy", "version": "v3", "quote": "nope", "relevance": 2}]
    )

    with pytest.raises(ValueError, match="t-001: quote not found"):
        resolve_passages(item, FIXTURE_DOCS)


def test_resolve_ambiguous_quote_raises() -> None:
    item = _item(
        passages=[{"doc_id": "refund-policy", "version": "v3", "quote": "refund", "relevance": 1}]
    )

    with pytest.raises(ValueError, match="occurs"):
        resolve_passages(item, FIXTURE_DOCS)


def test_resolve_unknown_document_raises() -> None:
    item = _item(
        passages=[{"doc_id": "refund-policy", "version": "v9", "quote": "x", "relevance": 1}]
    )

    with pytest.raises(ValueError, match="refund-policy v9"):
        resolve_passages(item, FIXTURE_DOCS)


def test_unanswerable_with_passages_rejected() -> None:
    with pytest.raises(ValueError, match="passages"):
        _item(answerable=False, category="unanswerable")


def test_answerable_without_passages_rejected() -> None:
    with pytest.raises(ValueError, match="passages"):
        _item(passages=[])


def test_load_reports_line_number(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(_item().model_dump_json() + "\n{not json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        load_golden(path)


def test_load_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    line = _item().model_dump_json()
    path.write_text(f"{line}\n\n{line}\n", encoding="utf-8")  # blank lines are skipped

    with pytest.raises(ValueError, match="duplicate id t-001"):
        load_golden(path)


def test_golden_v0_shape() -> None:
    items = load_golden(GOLDEN)
    counts = Counter(i.category for i in items)

    assert len(items) == 42
    assert all(counts[c] == 6 for c in get_args(Category))
    assert sum(i.origin == "seed" for i in items) == 5
    assert not any(i.reviewed for i in items)


def test_every_golden_quote_resolves() -> None:
    docs = load_corpus(SAMPLE_DOCS.glob("*.pdf"))

    for item in load_golden(GOLDEN):
        resolve_passages(item, docs)  # raises on a missing or ambiguous quote


def test_superseded_items_point_at_current_version() -> None:
    for item in load_golden(GOLDEN):
        if item.category == "superseded":
            assert all((p.doc_id, p.version) != ("refund-policy", "v2") for p in item.passages)


def test_restricted_items_use_roles_that_cannot_see_the_document() -> None:
    docs = load_corpus(SAMPLE_DOCS.glob("*.pdf"))
    roles = {key[0]: doc.meta.allowed_roles for key, doc in docs.items()}

    for item in load_golden(GOLDEN):
        if item.category == "permission_restricted":
            assert item.must_cite, item.id  # names the document the role must not see
            assert all(item.role not in roles[d] for d in item.must_cite), item.id


def test_golden_mini_resolves_against_fixtures() -> None:
    items = load_golden(GOLDEN_MINI)

    assert len(items) == 5
    for item in items:
        resolve_passages(item, FIXTURE_DOCS)


def test_golden_file_is_one_json_object_per_line() -> None:
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            assert isinstance(json.loads(line), dict)
