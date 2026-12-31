import io

import pdfplumber
import pdfplumber.page
import pytest
from pypdf import PdfReader, PdfWriter

from app.corpus.writer import pdf_properties, render_blocks, render_pdf
from app.rag.models import DocumentMeta
from app.rag.pdf_parser import PdfError, parse_pdf
from tests.fixtures.policies import LONG_CLAUSE, MINI, pdf

pytestmark = pytest.mark.unit


def _encrypted(data: bytes) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    writer.encrypt("pw")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _blank_pdf_with_properties(meta: DocumentMeta) -> bytes:
    # render_blocks always draws the title block, so it can't make a text-free PDF.
    writer = PdfWriter()
    writer.add_blank_page(595, 842)
    writer.metadata = pdf_properties(meta)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_meta_from_properties() -> None:
    doc = parse_pdf(pdf(MINI))

    assert doc.meta == MINI.meta


def test_headings_found() -> None:
    doc = parse_pdf(pdf(MINI))

    assert [(h.kind, h.number, h.title) for h in doc.headings] == [
        ("section", "§2", "Refund window"),
        ("clause", "§2.1", "Standard window"),
        ("clause", "§2.2", "Opened software"),
        ("section", "§3", "Damaged items"),
        ("clause", "§3.4", "Evidence"),
    ]
    assert all(doc.text[h.start : h.end] == f"{h.number} {h.title}" for h in doc.headings)


def test_header_and_footer_dropped() -> None:
    text = parse_pdf(pdf(LONG_CLAUSE)).text

    assert "Page 1" not in text
    assert "Page 2" not in text
    assert text.count(LONG_CLAUSE.meta.title + " " + LONG_CLAUSE.meta.version) == 0


def test_paragraph_across_page_break() -> None:
    doc = parse_pdf(pdf(LONG_CLAUSE))
    para = LONG_CLAUSE.sections[0].clauses[0].paragraphs[0]

    assert para in doc.text  # one paragraph, single spaces, nothing injected
    start = doc.text.index(para)
    assert doc.page_at(start) == 1
    assert doc.page_at(start + len(para) - 1) == 2


def test_non_bold_section_sign_is_body() -> None:
    data = render_blocks(
        MINI.meta,
        [
            ("section", "§1 Scope"),
            ("clause", "§1.1 Who"),
            ("para", "§3 applies when the item arrived damaged."),
        ],
    )

    doc = parse_pdf(data)

    assert [h.number for h in doc.headings] == ["§1", "§1.1"]
    assert "§3 applies when the item arrived damaged." in doc.text


def test_missing_properties_named() -> None:
    data = render_pdf(MINI, properties={"/EkoaDocId": None, "/EkoaAllowedRoles": None})

    with pytest.raises(PdfError, match="EkoaDocId.*EkoaAllowedRoles"):
        parse_pdf(data)


def test_properties_checked_before_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    # A real-world PDF without our properties must be rejected by name, without laying
    # out its pages first (slow on long files, and pages pdfminer can't lay out would
    # otherwise turn the answer into "not a readable PDF").
    def broken_layout(*args: object, **kwargs: object) -> object:
        raise RuntimeError("layout failed")

    monkeypatch.setattr(pdfplumber.page.Page, "extract_text_lines", broken_layout)
    data = render_pdf(MINI, properties={"/EkoaDocId": None})

    with pytest.raises(PdfError, match="missing PDF properties: EkoaDocId"):
        parse_pdf(data)


def test_unknown_role_rejected() -> None:
    data = render_pdf(MINI, properties={"/EkoaAllowedRoles": "intern,admin"})

    with pytest.raises(PdfError, match="intern"):
        parse_pdf(data)


def test_not_a_pdf() -> None:
    with pytest.raises(PdfError, match="not a PDF"):
        parse_pdf(b"## markdown\n")


def test_unreadable_pdf() -> None:
    with pytest.raises(PdfError, match="not a readable PDF"):
        parse_pdf(b"%PDF-1.4\nthis is not really a pdf")


def test_encrypted_rejected() -> None:
    with pytest.raises(PdfError, match="encrypted"):
        parse_pdf(_encrypted(pdf(MINI)))


def test_no_text_layer_rejected() -> None:
    with pytest.raises(PdfError, match="no text layer"):
        parse_pdf(_blank_pdf_with_properties(MINI.meta))


def test_same_pdf_same_text() -> None:
    assert parse_pdf(pdf(MINI)).text == parse_pdf(pdf(MINI)).text
