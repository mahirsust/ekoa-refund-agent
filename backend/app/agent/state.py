from typing import Literal, TypedDict

from app.rag.generator import Answer
from app.rag.retriever import RetrievedChunk

Intent = Literal["question", "action"]


class AgentState(TypedDict):
    question: str
    role: str
    intent: Intent | None
    chunks: list[RetrievedChunk]
    answer: Answer | None
