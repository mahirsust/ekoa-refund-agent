import datetime as dt
from typing import Literal

from pydantic import BaseModel, field_validator

from app.core.roles import Role

# How `search` retrieves: one query type alone, the two fused, or fused then reranked.
RetrievalMode = Literal["dense", "bm25", "rrf", "dbsf", "rrf_rerank"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "rrf", "dbsf", "rrf_rerank")


class DocumentMeta(BaseModel):
    """Metadata of a policy document (read from its PDF properties)."""

    doc_id: str
    title: str
    version: str
    effective_date: str
    is_current: bool
    allowed_roles: list[Role]
    department: str

    @field_validator("effective_date", mode="before")
    @classmethod
    def _date_to_str(cls, value: object) -> object:
        # Accept a date object as well as the ISO string; store the string.
        return value.isoformat() if isinstance(value, dt.date) else value


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    version: str
    effective_date: str
    is_current: bool
    allowed_roles: list[str]
    department: str
    section_path: list[str]
    clause_id: str
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    chunk_type: Literal["text", "table", "list"]
    parent_id: str | None
    header: str
    text: str

    @property
    def embed_text(self) -> str:
        return self.header + "\n" + self.text
