import pytest

from app.llm.fake import FakeChat
from app.rag.chunking import chunk_parsed
from app.rag.generator import DECLINE_TEXT, generate_answer, parse_citations
from app.rag.pdf_parser import parse_pdf
from app.rag.retriever import RetrievedChunk
from tests.fixtures.policies import MINI, pdf

pytestmark = pytest.mark.unit


@pytest.fixture
def chunks() -> list[RetrievedChunk]:
    by_id = {c.clause_id: c for c in chunk_parsed(parse_pdf(pdf(MINI)))}
    order = ["§3.4", "§2.1", "§2.2"]
    return [RetrievedChunk(chunk=by_id[cid], score=1.0 - i / 10) for i, cid in enumerate(order)]


def test_parse_citations() -> None:
    assert parse_citations("a [1] b [2, 3] c [1]", 3) == [1, 2, 3]


def test_out_of_range_citations_dropped() -> None:
    assert parse_citations("x [7] y [2]", 5) == [2]
    assert parse_citations("x [0] y", 5) == []


def test_answer_with_citations(chunks: list[RetrievedChunk]) -> None:
    answer = generate_answer(FakeChat(["Photo needed [1]."]), "Do I need a photo?", chunks)

    assert not answer.declined
    assert answer.text == "Photo needed [1]."
    assert len(answer.citations) == 1
    citation = answer.citations[0]
    assert (citation.n, citation.clause_id) == (1, "§3.4")
    assert citation.doc_title == "Refund Policy"
    assert citation.version == "v3"
    assert citation.chunk_id == chunks[0].chunk.chunk_id
    assert "photo" in citation.text
    assert (citation.page_start, citation.page_end) == (
        chunks[0].chunk.page_start,
        chunks[0].chunk.page_end,
    )


def test_invalid_markers_removed_from_text(chunks: list[RetrievedChunk]) -> None:
    answer = generate_answer(FakeChat(["Photo [1] needed [9]."]), "q", chunks)

    assert answer.text == "Photo [1] needed."
    assert [c.n for c in answer.citations] == [1]


def test_not_found_sentinel_declines(chunks: list[RetrievedChunk]) -> None:
    answer = generate_answer(FakeChat(["NOT_FOUND"]), "Crypto refunds?", chunks)

    assert answer.declined
    assert answer.text == DECLINE_TEXT
    assert answer.citations == []


def test_uncited_answer_declines(chunks: list[RetrievedChunk]) -> None:
    answer = generate_answer(FakeChat(["Refunds take 30 days."]), "q", chunks)

    assert answer.declined
    assert answer.text == DECLINE_TEXT
    assert answer.citations == []


@pytest.mark.parametrize("reply", ["[1]", " [1] [2, 3]. ", "[1]\n"])
def test_marker_only_answer_declines(chunks: list[RetrievedChunk], reply: str) -> None:
    # Seen with qwen2.5:3b-instruct: a valid citation with no sentence is not an answer.
    answer = generate_answer(FakeChat([reply]), "Partial returns?", chunks)

    assert answer.declined
    assert answer.text == DECLINE_TEXT
    assert answer.citations == []


def test_no_chunks_skips_model() -> None:
    chat = FakeChat([])

    answer = generate_answer(chat, "q", [])

    assert answer.declined
    assert answer.text == DECLINE_TEXT
    assert chat.calls == []


def test_prompt_contains_numbered_headers(chunks: list[RetrievedChunk]) -> None:
    chat = FakeChat(["NOT_FOUND"])

    generate_answer(chat, "Do I need a photo?", chunks)

    messages, _ = chat.calls[0]
    user = next(m["content"] for m in messages if m["role"] == "user")
    assert "[1] Refund Policy v3 (effective" in user
    assert "[3] Refund Policy v3 (effective" in user
    assert "Do I need a photo?" in user
