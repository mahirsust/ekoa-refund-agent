"""Read a policy PDF into metadata, normalised text, headings and a page map.

Layout-aware (pdfplumber): a line is a heading only if it is entirely bold AND matches
the `§` numbering; running headers and footers are dropped by position. The normalised
text is the contract that chunk spans and golden-set quotes index into, so it must be
the same every time for the same PDF:

- blocks (headings, paragraphs) are joined with a blank line ("\\n\\n");
- lines inside a paragraph are joined with one space;
- a paragraph ends at a heading, or when the gap to the previous body line exceeds 16 pt;
- a body line at the top of a page continues the paragraph from the previous page.
"""

import io
import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Literal

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect
from pydantic import ValidationError

from app.rag.models import DocumentMeta

BAND = 48  # header/footer band, in points from the page edge
PARAGRAPH_GAP = 16  # a larger gap between body lines starts a new paragraph

_SECTION = re.compile(r"^§(\d+) (.+)$")
_CLAUSE = re.compile(r"^§(\d+(?:\.\d+)+) (.+)$")

# Info-dictionary keys (without the leading slash, as pdfplumber reports them) in the
# order errors name them, mapped to DocumentMeta fields.
_PROPERTIES = {
    "Title": "title",
    "EkoaDocId": "doc_id",
    "EkoaVersion": "version",
    "EkoaEffectiveDate": "effective_date",
    "EkoaIsCurrent": "is_current",
    "EkoaAllowedRoles": "allowed_roles",
    "EkoaDepartment": "department",
}


class PdfError(ValueError):
    """A PDF that can't be ingested; the message is shown to users as is."""


@dataclass(frozen=True)
class Heading:
    kind: Literal["section", "clause"]
    number: str
    title: str
    start: int  # offset of the heading line in `text`
    end: int  # offset just after it


@dataclass(frozen=True)
class ParsedDocument:
    meta: DocumentMeta
    text: str
    headings: list[Heading]
    page_starts: list[int]  # offset of each page's first character, page 1 first

    def page_at(self, offset: int) -> int:
        """1-based page holding the character at `offset`."""
        return max(1, bisect_right(self.page_starts, offset))


def _is_encryption_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    todo: list[object] = [exc]
    while todo:
        item = todo.pop()
        if not isinstance(item, BaseException) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, PDFEncryptionError | PDFPasswordIncorrect):
            return True
        todo.extend([item.__cause__, item.__context__, *item.args])
    return False


def _read(data: bytes) -> tuple[DocumentMeta, list[tuple[float, list[dict[str, Any]]]]]:
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            # Properties first: a PDF without them is rejected before any page is laid out.
            meta = _meta(dict(pdf.metadata))
            pages = [
                (float(page.height), page.extract_text_lines(return_chars=True))
                for page in pdf.pages
            ]
    except PdfError:
        raise
    except Exception as exc:  # pdfminer raises many unrelated types for broken files
        if _is_encryption_error(exc):
            raise PdfError("PDF is encrypted") from exc
        raise PdfError("File is not a readable PDF") from exc
    return meta, pages


def _meta(info: dict[str, Any]) -> DocumentMeta:
    values = {key: info.get(key) for key in _PROPERTIES}
    missing = [key for key, value in values.items() if not isinstance(value, str) or not value]
    if missing:
        raise PdfError(f"missing PDF properties: {', '.join(missing)}")
    is_current = values["EkoaIsCurrent"]
    if is_current not in ("true", "false"):
        raise PdfError(
            f"invalid PDF properties: EkoaIsCurrent must be true or false, got {is_current!r}"
        )
    raw: dict[str, object] = {field: values[key] for key, field in _PROPERTIES.items()}
    raw["is_current"] = is_current == "true"
    raw["allowed_roles"] = [r.strip() for r in str(values["EkoaAllowedRoles"]).split(",")]
    try:
        return DocumentMeta.model_validate(raw)
    except ValidationError as exc:
        raise PdfError(f"invalid PDF properties: {exc}") from exc


def _is_bold(line: dict[str, Any]) -> bool:
    chars = [c for c in line["chars"] if not c["text"].isspace()]
    return bool(chars) and all("Bold" in c["fontname"] for c in chars)


def _heading(line: dict[str, Any]) -> tuple[Literal["section", "clause"], str, str] | None:
    if not _is_bold(line):
        return None
    text: str = line["text"]
    if m := _SECTION.match(text):
        return "section", f"§{m.group(1)}", m.group(2)
    if m := _CLAUSE.match(text):
        return "clause", f"§{m.group(1)}", m.group(2)
    return None


def parse_pdf(data: bytes) -> ParsedDocument:
    if not data.startswith(b"%PDF-"):
        raise PdfError("File is not a PDF")
    meta, pages = _read(data)

    parts: list[str] = []
    pos = 0
    headings: list[Heading] = []
    page_starts: list[int] = []
    in_paragraph = False

    def put(s: str) -> None:
        nonlocal pos
        parts.append(s)
        pos += len(s)

    def new_block() -> None:
        if pos:
            put("\n\n")

    for height, lines in pages:
        page_start: int | None = None
        prev_top: float | None = None  # None at a page top: body continues the paragraph
        for line in lines:
            if line["top"] < BAND or line["bottom"] > height - BAND:
                continue
            text: str = line["text"].strip()
            if not text:
                continue
            heading = _heading(line)
            if heading is not None:
                new_block()
                if page_start is None:
                    page_start = pos
                kind, number, title = heading
                start = pos
                put(text)
                headings.append(Heading(kind, number, title, start, pos))
                in_paragraph = False
            else:
                continues = in_paragraph and (
                    prev_top is None or line["top"] - prev_top <= PARAGRAPH_GAP
                )
                if continues:
                    put(" ")
                else:
                    new_block()
                if page_start is None:
                    page_start = pos
                put(text)
                in_paragraph = True
            prev_top = line["top"]
        page_starts.append(pos if page_start is None else page_start)

    if not parts:
        raise PdfError("PDF has no text layer (scanned PDFs are not supported yet)")
    return ParsedDocument(
        meta=meta, text="".join(parts), headings=headings, page_starts=page_starts
    )
