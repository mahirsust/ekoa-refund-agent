from pydantic import BaseModel

from app.rag.models import DocumentMeta


class PolicyClause(BaseModel):
    number: str  # "§2.1"
    title: str
    paragraphs: list[str]


class PolicySection(BaseModel):
    number: str  # "§2"
    title: str
    clauses: list[PolicyClause]


class PolicyDoc(BaseModel):
    meta: DocumentMeta
    sections: list[PolicySection]
