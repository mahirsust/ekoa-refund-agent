import re

from pydantic import BaseModel

from app.agent.prompts import ANSWER_SYSTEM, NOT_FOUND, answer_user_message
from app.llm.base import ChatModel
from app.rag.retriever import RetrievedChunk

DECLINE_TEXT = "I couldn't find this in the documents you have access to."

# [1] or [1, 2], with the whitespace before it so a removed marker leaves no gap
_MARKER = re.compile(r"(\s*)\[(\d+(?:\s*,\s*\d+)*)\]")


class Citation(BaseModel):
    n: int
    chunk_id: str
    clause_id: str
    doc_title: str
    version: str
    section_path: list[str]
    page_start: int
    page_end: int
    text: str


class Answer(BaseModel):
    text: str
    citations: list[Citation]
    declined: bool


def _numbers(group: str) -> list[int]:
    return [int(x) for x in group.split(",")]


def parse_citations(text: str, n_chunks: int) -> list[int]:
    """Sorted unique 1-based source numbers within 1..n_chunks."""
    found = {n for m in _MARKER.finditer(text) for n in _numbers(m.group(2))}
    return sorted(n for n in found if 1 <= n <= n_chunks)


def _drop_invalid_markers(text: str, n_chunks: int) -> str:
    def keep_valid(m: re.Match[str]) -> str:
        valid = [n for n in _numbers(m.group(2)) if 1 <= n <= n_chunks]
        return f"{m.group(1)}[{', '.join(map(str, valid))}]" if valid else ""

    return _MARKER.sub(keep_valid, text)


def _decline() -> Answer:
    return Answer(text=DECLINE_TEXT, citations=[], declined=True)


def generate_answer(chat: ChatModel, question: str, chunks: list[RetrievedChunk]) -> Answer:
    if not chunks:
        return _decline()

    sources = [(rc.chunk.header, rc.chunk.text) for rc in chunks]
    reply = chat.complete(
        [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": answer_user_message(question, sources)},
        ]
    ).strip()

    if NOT_FOUND in reply:
        return _decline()
    cited = parse_citations(reply, len(chunks))
    if not cited:
        return _decline()
    if not re.search(r"\w", _MARKER.sub("", reply)):
        # Citations with no sentence (small models sometimes reply just "[1]").
        return _decline()

    citations = [
        Citation(
            n=n,
            chunk_id=chunks[n - 1].chunk.chunk_id,
            clause_id=chunks[n - 1].chunk.clause_id,
            doc_title=chunks[n - 1].chunk.title,
            version=chunks[n - 1].chunk.version,
            section_path=chunks[n - 1].chunk.section_path,
            page_start=chunks[n - 1].chunk.page_start,
            page_end=chunks[n - 1].chunk.page_end,
            text=chunks[n - 1].chunk.text,
        )
        for n in cited
    ]
    text = _drop_invalid_markers(reply, len(chunks))
    return Answer(text=text, citations=citations, declined=False)
