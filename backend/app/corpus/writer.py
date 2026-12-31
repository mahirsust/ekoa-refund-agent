"""Render policy documents to PDF with the layout the parser relies on.

Layout contract (see the slice 2 plan): A4, 56 pt margins; running header and footer in
Helvetica 8 pt outside the body area; section headings Helvetica-Bold 14 pt, clause
headings Helvetica-Bold 11 pt, body Helvetica 10 pt (leading 13, 10 pt after each
paragraph). Document metadata is written as custom `/Ekoaâ€¦` info-dictionary keys.

reportlab's invariant mode fixes the creation date and file ID, so the same input always
gives the same bytes; reportlab cannot write custom info keys, so pypdf adds them.
"""

import io
from typing import Any, Literal
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate

from app.corpus.model import PolicyDoc
from app.rag.models import DocumentMeta

Block = tuple[Literal["section", "clause", "para"], str]

MARGIN = 56
_PAGE_WIDTH, _PAGE_HEIGHT = A4

_STYLES: dict[str, ParagraphStyle] = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18, leading=22),
    "subtitle": ParagraphStyle(
        "subtitle", fontName="Helvetica", fontSize=10, leading=13, spaceAfter=16
    ),
    "section": ParagraphStyle(
        "section", fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=8, spaceAfter=4
    ),
    "clause": ParagraphStyle(
        "clause", fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=4, spaceAfter=4
    ),
    "para": ParagraphStyle("para", fontName="Helvetica", fontSize=10, leading=13, spaceAfter=10),
}


def pdf_properties(meta: DocumentMeta) -> dict[str, str]:
    return {
        "/Title": meta.title,
        "/EkoaDocId": meta.doc_id,
        "/EkoaVersion": meta.version,
        "/EkoaEffectiveDate": meta.effective_date,
        "/EkoaIsCurrent": "true" if meta.is_current else "false",
        "/EkoaAllowedRoles": ",".join(meta.allowed_roles),
        "/EkoaDepartment": meta.department,
    }


def _blocks(doc: PolicyDoc) -> list[Block]:
    blocks: list[Block] = []
    for section in doc.sections:
        blocks.append(("section", f"{section.number} {section.title}"))
        for clause in section.clauses:
            blocks.append(("clause", f"{clause.number} {clause.title}"))
            blocks.extend(("para", p) for p in clause.paragraphs)
    return blocks


def _layout(meta: DocumentMeta, blocks: list[Block]) -> bytes:
    buf = io.BytesIO()
    running_header = f"{meta.title} {meta.version}"

    def decorate(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(MARGIN, _PAGE_HEIGHT - 30, running_header)
        canvas.drawString(MARGIN, 20, f"Page {doc.page}")
        canvas.restoreState()

    template = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=meta.title,
        invariant=1,
    )
    story: list[Flowable] = [
        Paragraph(escape(meta.title), _STYLES["title"]),
        Paragraph(
            escape(f"Version {meta.version} Â· Effective {meta.effective_date}"),
            _STYLES["subtitle"],
        ),
    ]
    story.extend(Paragraph(escape(text), _STYLES[kind]) for kind, text in blocks)
    template.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buf.getvalue()


def render_blocks(
    meta: DocumentMeta,
    blocks: list[Block],
    *,
    properties: dict[str, str | None] | None = None,
) -> bytes:
    """Render blocks to PDF. `properties` overrides info keys; a `None` value removes one."""
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(_layout(meta, blocks))))
    info: dict[str, str | None] = {str(k): str(v) for k, v in (writer.metadata or {}).items()}
    info.update(pdf_properties(meta))
    info.update(properties or {})
    writer.metadata = {k: v for k, v in info.items() if v is not None}
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def render_pdf(doc: PolicyDoc, *, properties: dict[str, str | None] | None = None) -> bytes:
    return render_blocks(doc.meta, _blocks(doc), properties=properties)
