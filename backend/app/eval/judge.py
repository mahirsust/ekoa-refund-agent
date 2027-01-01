"""Three judged answer metrics, scored by a local judge model.

They follow Ragas's definitions, with our own short prompts (no Ragas):

- Faithfulness: the share of the answer's factual statements that the sources support.
- Answer accuracy: agreement with the reference answer, rated 0-2 twice with the two
  swapped (Ragas's dual-judge idea), scaled to 0-1.
- Response relevancy: mean cosine similarity between the question and three questions the
  judge writes for the answer.

Each judge call sends a JSON schema and validates the reply; an invalid reply is retried
once, and a second failure makes that metric missing (`None`), never zero.
"""

import math
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.llm.base import ChatModel, Embedder

ATTEMPTS = 2


class Statement(BaseModel):
    statement: str
    supported: bool


class JudgeScores(BaseModel):
    faithfulness: float | None
    statements: list[Statement]  # kept so a low faithfulness score can be read
    answer_accuracy: float | None
    response_relevancy: float | None


class _Statements(BaseModel):
    statements: list[Statement] = Field(min_length=1)


class _Rating(BaseModel):
    rating: Literal[0, 1, 2]


class _Questions(BaseModel):
    questions: list[str] = Field(min_length=3, max_length=3)


FAITHFULNESS_SYSTEM = """You check whether an answer is supported by its sources.
Split the answer into its factual statements (ignore citation markers such as [1]).
For each statement, say whether the sources support it: supported is true only if the
sources state it or it follows directly from them. Use no outside knowledge.
Reply as JSON: {"statements": [{"statement": "...", "supported": true}]}"""

ACCURACY_SYSTEM = """You compare a candidate answer with a reference answer to the same question.
Rate how well the candidate agrees with the reference:
2 = it states the same facts as the reference (wording may differ),
1 = it is partly right: some facts match, some are missing or different,
0 = it contradicts the reference or does not answer the question.
Reply as JSON: {"rating": 0, 1 or 2}"""

RELEVANCY_SYSTEM = """Read the answer and write the three questions it most directly answers.
Write them as a person asking about company refund policy would.
Reply as JSON: {"questions": ["...", "...", "..."]}"""


def source_text(doc_id: str, version: str, clause_id: str, text: str) -> str:
    """One source as the judge sees it: where it is from, then its text."""
    return f"{doc_id} {version} {clause_id}\n{text}"


def _ask[T: BaseModel](judge: ChatModel, system: str, user: str, model: type[T]) -> T | None:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for _ in range(ATTEMPTS):
        reply = judge.complete(messages, json_schema=model.model_json_schema())
        try:
            return model.model_validate_json(reply)
        except ValidationError:
            continue
    return None


def judge_faithfulness(judge: ChatModel, answer: str, sources: list[str]) -> list[Statement] | None:
    numbered = "\n\n".join(f"[{n}] {s}" for n, s in enumerate(sources, start=1))
    found = _ask(
        judge, FAITHFULNESS_SYSTEM, f"Sources:\n\n{numbered}\n\nAnswer:\n{answer}", _Statements
    )
    return None if found is None else found.statements


def faithfulness_score(statements: list[Statement]) -> float:
    return sum(s.supported for s in statements) / len(statements)


def _rate(judge: ChatModel, question: str, candidate: str, reference: str) -> int | None:
    user = (
        f"Question:\n{question}\n\nCandidate answer:\n{candidate}\n\nReference answer:\n{reference}"
    )
    found = _ask(judge, ACCURACY_SYSTEM, user, _Rating)
    return None if found is None else found.rating


def judge_accuracy(judge: ChatModel, question: str, answer: str, reference: str) -> float | None:
    first = _rate(judge, question, answer, reference)
    if first is None:
        return None
    second = _rate(judge, question, reference, answer)
    if second is None:
        return None
    return (first + second) / 4


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def judge_relevancy(
    judge: ChatModel, embedder: Embedder, question: str, answer: str
) -> float | None:
    found = _ask(judge, RELEVANCY_SYSTEM, f"Answer:\n{answer}", _Questions)
    if found is None:
        return None
    original, *generated = embedder.embed([question, *found.questions])
    return sum(_cosine(original, g) for g in generated) / len(generated)


def judge_item(
    judge: ChatModel,
    embedder: Embedder,
    question: str,
    answer: str,
    reference: str,
    sources: list[str],
) -> JudgeScores:
    statements = judge_faithfulness(judge, answer, sources)
    return JudgeScores(
        faithfulness=None if statements is None else faithfulness_score(statements),
        statements=statements or [],
        answer_accuracy=judge_accuracy(judge, question, answer, reference),
        response_relevancy=judge_relevancy(judge, embedder, question, answer),
    )
