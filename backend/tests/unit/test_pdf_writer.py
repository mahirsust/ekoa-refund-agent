import io

import pdfplumber
import pytest

from app.corpus.model import PolicyClause, PolicyDoc, PolicySection
from app.corpus.writer import render_pdf
from app.rag.models import DocumentMeta

pytestmark = pytest.mark.unit

DOC = PolicyDoc(
    meta=DocumentMeta(
        doc_id="refund-policy",
        title="Refund Policy",
        version="v3",
        effective_date="2026-09-01",
        is_current=True,
        allowed_roles=["employee", "support_agent", "finance_manager", "admin"],
        department="customer-service",
    ),
    sections=[
        PolicySection(
            number="§2",
            title="Refund window",
            clauses=[
                PolicyClause(
                    number="§2.1",
                    title="Standard window",
                    paragraphs=["Customers may request a refund within 30 days of delivery."],
                )
            ],
        ),
        PolicySection(
            number="§3",
            title="Damaged items",
            clauses=[
                PolicyClause(
                    number="§3.4",
                    title="Evidence",
                    paragraphs=["Refunds for damaged items require a photo & a <note>."],
                )
            ],
        ),
    ],
)


def test_same_input_same_bytes() -> None:
    assert render_pdf(DOC) == render_pdf(DOC)


def test_properties_written() -> None:
    with pdfplumber.open(io.BytesIO(render_pdf(DOC))) as pdf:
        m = pdf.metadata
    assert m["Title"] == "Refund Policy"
    assert m["EkoaDocId"] == "refund-policy"
    assert m["EkoaVersion"] == "v3"
    assert m["EkoaEffectiveDate"] == "2026-09-01"
    assert m["EkoaIsCurrent"] == "true"
    assert m["EkoaAllowedRoles"] == "employee,support_agent,finance_manager,admin"
    assert m["EkoaDepartment"] == "customer-service"


def test_property_override_removes_key() -> None:
    data = render_pdf(DOC, properties={"/EkoaVersion": None})
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        assert "EkoaVersion" not in pdf.metadata


def test_heading_fonts() -> None:
    with pdfplumber.open(io.BytesIO(render_pdf(DOC))) as pdf:
        lines = pdf.pages[0].extract_text_lines(return_chars=True)
    section = next(ln for ln in lines if ln["text"] == "§2 Refund window")
    clause = next(ln for ln in lines if ln["text"] == "§2.1 Standard window")
    assert section["chars"][0]["fontname"].endswith("Helvetica-Bold")
    assert round(section["chars"][0]["size"]) == 14
    assert clause["chars"][0]["fontname"].endswith("Helvetica-Bold")
    assert round(clause["chars"][0]["size"]) == 11


def test_special_characters_survive() -> None:
    with pdfplumber.open(io.BytesIO(render_pdf(DOC))) as pdf:
        text = pdf.pages[0].extract_text()
    assert "a photo & a <note>." in text


def test_subtitle_reads_cleanly() -> None:
    with pdfplumber.open(io.BytesIO(render_pdf(DOC))) as pdf:
        text = pdf.pages[0].extract_text()

    assert "Version v3 · Effective 2026-09-01" in text
    assert "Â" not in text
