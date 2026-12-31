import pytest

from app.core.config import REPO_ROOT
from app.corpus.content import CORPUS, SAMPLE_DOCS, corpus_filename
from app.corpus.model import PolicyDoc
from app.corpus.writer import render_pdf
from app.rag.chunking import chunk_parsed
from app.rag.pdf_parser import parse_pdf

pytestmark = pytest.mark.unit


def _doc(doc_id: str, version: str) -> PolicyDoc:
    return next(d for d in CORPUS if (d.meta.doc_id, d.meta.version) == (doc_id, version))


def test_sample_docs_location() -> None:
    assert SAMPLE_DOCS == REPO_ROOT / "data" / "sample_docs"


def test_committed_pdfs_match_content() -> None:
    names = sorted(p.name for p in SAMPLE_DOCS.glob("*.pdf"))

    assert names == sorted(corpus_filename(d) for d in CORPUS)
    for doc in CORPUS:
        committed = (SAMPLE_DOCS / corpus_filename(doc)).read_bytes()
        assert committed == render_pdf(doc), doc.meta.doc_id


def test_no_markdown_left() -> None:
    assert not list(SAMPLE_DOCS.glob("*.md"))


def test_six_documents() -> None:
    assert sorted((d.meta.doc_id, d.meta.version) for d in CORPUS) == [
        ("finance-refund-controls", "v1"),
        ("refund-approval-matrix", "v1"),
        ("refund-policy", "v2"),
        ("refund-policy", "v3"),
        ("returns-and-shipping", "v1"),
        ("support-refund-procedures", "v1"),
    ]


def test_every_doc_parses_back() -> None:
    for doc in CORPUS:
        chunks = chunk_parsed(parse_pdf(render_pdf(doc)))
        expected = [c.number for s in doc.sections for c in s.clauses]
        assert [c.clause_id for c in chunks] == expected, doc.meta.doc_id
        texts = {c.clause_id: c.text for c in chunks}
        for section in doc.sections:
            for clause in section.clauses:
                assert texts[clause.number] == "\n\n".join(clause.paragraphs), clause.number
        assert all(c.allowed_roles == list(doc.meta.allowed_roles) for c in chunks)


def test_refund_policy_v3_text_unchanged() -> None:
    chunks = {
        c.clause_id: c.text
        for c in chunk_parsed(parse_pdf(render_pdf(_doc("refund-policy", "v3"))))
    }

    assert chunks["§2.1"].startswith(
        "Customers may request a refund within 30 days of the delivery date."
    )
    assert "photo of the damage taken within 7 days of delivery" in chunks["§3.4"]
    assert len(chunks) == 15


def test_v2_superseded_facts() -> None:
    v2 = _doc("refund-policy", "v2")
    text = " ".join(p for s in v2.sections for c in s.clauses for p in c.paragraphs)

    assert v2.meta.is_current is False
    assert "14 days" in text
    assert "$300.00" in text
    assert "3 days" in text


def test_finance_only_roles() -> None:
    assert _doc("finance-refund-controls", "v1").meta.allowed_roles == ["finance_manager", "admin"]


def test_identifiers_present() -> None:
    procedures = _doc("support-refund-procedures", "v1")
    text = " ".join(p for s in procedures.sections for c in s.clauses for p in c.paragraphs)

    for code in ("RC-DMG", "RC-LATE", "RC-WRONG", "RC-SW", "ESC-FIN"):
        assert code in text
