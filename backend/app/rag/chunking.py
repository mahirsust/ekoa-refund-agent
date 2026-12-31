"""Structure-aware chunking: one chunk per clause, prefixed with a context header."""

from uuid import NAMESPACE_URL, uuid5

from app.rag.models import Chunk
from app.rag.pdf_parser import Heading, ParsedDocument, PdfError


def chunk_parsed(doc: ParsedDocument) -> list[Chunk]:
    """One chunk per clause. A clause's text runs from its heading to the next heading;
    character spans index into `doc.text`."""
    meta = doc.meta
    chunks: list[Chunk] = []
    seen: set[str] = set()
    section: Heading | None = None
    for i, heading in enumerate(doc.headings):
        if heading.kind == "section":
            section = heading
            continue
        if section is None:
            raise PdfError(f"clause {heading.number} appears before any section")
        if heading.number in seen:
            raise PdfError(f"duplicate clause {heading.number}")
        seen.add(heading.number)

        body_end = doc.headings[i + 1].start if i + 1 < len(doc.headings) else len(doc.text)
        raw = doc.text[heading.end : body_end]
        text = raw.strip()
        char_start = heading.end + (len(raw) - len(raw.lstrip()))
        char_end = char_start + len(text)

        section_label = f"{section.number} {section.title}"
        clause_label = f"{heading.number} {heading.title}"
        chunks.append(
            Chunk(
                chunk_id=str(
                    uuid5(NAMESPACE_URL, f"{meta.doc_id}:{meta.version}:{heading.number}")
                ),
                doc_id=meta.doc_id,
                title=meta.title,
                version=meta.version,
                effective_date=meta.effective_date,
                is_current=meta.is_current,
                allowed_roles=list(meta.allowed_roles),
                department=meta.department,
                section_path=[section_label, clause_label],
                clause_id=heading.number,
                char_start=char_start,
                char_end=char_end,
                page_start=doc.page_at(char_start),
                page_end=doc.page_at(max(char_start, char_end - 1)),
                chunk_type="text",
                parent_id=section.number,
                header=(
                    f"{meta.title} {meta.version} (effective {meta.effective_date})"
                    f" > {section_label} > {clause_label}"
                ),
                text=text,
            )
        )
    return chunks
