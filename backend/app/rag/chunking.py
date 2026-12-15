"""Structure-aware chunking: one chunk per `###` clause, prefixed with a context header."""

import re
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import yaml
from pydantic import ValidationError

from app.rag.models import Chunk, DocumentMeta

_SECTION = re.compile(r"^##\s+(§\d+)\s+(.+?)\s*$")
_CLAUSE = re.compile(r"^###\s+(§\d+(?:\.\d+)+)\s+(.+?)\s*$")
_HEADING = re.compile(r"^#{1,6}\s")


def split_front_matter(markdown: str) -> tuple[dict[str, Any], str]:
    """Return (front matter, body). Line endings are normalised to `\\n` first,
    so character spans index into the normalised body."""
    text = markdown.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise ValueError("missing front matter")
    end = text.find("\n---\n", 4)
    if end == -1:
        raise ValueError("missing front matter: no closing '---'")
    try:
        meta = yaml.safe_load(text[4:end])
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid front matter: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError("invalid front matter: expected key: value pairs")
    return meta, text[end + len("\n---\n") :]


def _parse_meta(raw: dict[str, Any]) -> DocumentMeta:
    try:
        return DocumentMeta.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"invalid front matter: {exc}") from exc


def chunk_document(markdown: str) -> list[Chunk]:
    raw, body = split_front_matter(markdown)
    meta = _parse_meta(raw)

    # (start offset, line) for every line of the body
    lines: list[tuple[int, str]] = []
    pos = 0
    for line in body.split("\n"):
        lines.append((pos, line))
        pos += len(line) + 1

    chunks: list[Chunk] = []
    section: tuple[str, str] | None = None  # (id, "§3 Damaged items")
    for i, (start, line) in enumerate(lines):
        if m := _SECTION.match(line):
            section = (m.group(1), f"{m.group(1)} {m.group(2)}")
            continue
        m = _CLAUSE.match(line)
        if m is None:
            continue
        if section is None:
            raise ValueError(f"clause {m.group(1)} appears before any '##' section")
        clause_id, clause_label = m.group(1), f"{m.group(1)} {m.group(2)}"

        text_start = start + len(line) + 1
        text_end = next(
            (s for s, ln in lines[i + 1 :] if _HEADING.match(ln)),
            len(body),
        )
        raw_text = body[text_start:text_end]
        stripped = raw_text.strip()
        char_start = text_start + (len(raw_text) - len(raw_text.lstrip()))

        header = (
            f"{meta.title} {meta.version} (effective {meta.effective_date})"
            f" > {section[1]} > {clause_label}"
        )
        chunks.append(
            Chunk(
                chunk_id=str(uuid5(NAMESPACE_URL, f"{meta.doc_id}:{meta.version}:{clause_id}")),
                doc_id=meta.doc_id,
                title=meta.title,
                version=meta.version,
                effective_date=meta.effective_date,
                is_current=meta.is_current,
                allowed_roles=list(meta.allowed_roles),
                department=meta.department,
                section_path=[section[1], clause_label],
                clause_id=clause_id,
                char_start=char_start,
                char_end=char_start + len(stripped),
                chunk_type="text",
                parent_id=section[0],
                header=header,
                text=stripped,
            )
        )
    return chunks
