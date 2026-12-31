import pytest

from app.corpus.writer import render_blocks
from app.rag.chunking import chunk_parsed
from app.rag.pdf_parser import parse_pdf
from tests.fixtures.policies import LONG_CLAUSE, MINI, pdf

pytestmark = pytest.mark.unit

MINI_DOC = parse_pdf(pdf(MINI))


def test_one_chunk_per_clause() -> None:
    chunks = chunk_parsed(MINI_DOC)

    assert [c.clause_id for c in chunks] == ["§2.1", "§2.2", "§3.4"]


def test_header_format() -> None:
    evidence = next(c for c in chunk_parsed(MINI_DOC) if c.clause_id == "§3.4")

    assert evidence.header == (
        "Refund Policy v3 (effective 2026-09-01) > §3 Damaged items > §3.4 Evidence"
    )
    assert evidence.embed_text == evidence.header + "\n" + evidence.text


def test_clause_kept_whole() -> None:
    chunk = next(c for c in chunk_parsed(MINI_DOC) if "unless" in c.text)

    assert "Unactivated keys are refunded in full." in chunk.text


def test_metadata_inherited() -> None:
    for c in chunk_parsed(MINI_DOC):
        assert c.doc_id == "refund-policy"
        assert c.version == "v3"
        assert c.is_current is True
        assert c.allowed_roles == ["employee", "support_agent", "finance_manager", "admin"]
        assert c.effective_date == "2026-09-01"


def test_parent_and_section_path() -> None:
    evidence = next(c for c in chunk_parsed(MINI_DOC) if c.clause_id == "§3.4")

    assert evidence.parent_id == "§3"
    assert evidence.section_path == ["§3 Damaged items", "§3.4 Evidence"]


def test_chunk_ids_stable_and_unique() -> None:
    first = [c.chunk_id for c in chunk_parsed(MINI_DOC)]
    second = [c.chunk_id for c in chunk_parsed(parse_pdf(pdf(MINI)))]

    assert first == second
    assert len(set(first)) == 3


def test_char_spans_index_parsed_text() -> None:
    for c in chunk_parsed(MINI_DOC):
        assert MINI_DOC.text[c.char_start : c.char_end] == c.text


def test_pages_on_one_page() -> None:
    assert all((c.page_start, c.page_end) == (1, 1) for c in chunk_parsed(MINI_DOC))


def test_pages_span_break() -> None:
    (c,) = chunk_parsed(parse_pdf(pdf(LONG_CLAUSE)))

    assert c.page_start == 1
    assert c.page_end == 2


def test_clause_before_section_raises() -> None:
    data = render_blocks(MINI.meta, [("clause", "§2.1 Standard window"), ("para", "Text.")])

    with pytest.raises(ValueError, match="before any section"):
        chunk_parsed(parse_pdf(data))


def test_duplicate_clause_raises() -> None:
    data = render_blocks(
        MINI.meta,
        [
            ("section", "§2 Window"),
            ("clause", "§2.1 A"),
            ("para", "One."),
            ("clause", "§2.1 B"),
            ("para", "Two."),
        ],
    )

    with pytest.raises(ValueError, match="duplicate clause §2.1"):
        chunk_parsed(parse_pdf(data))
