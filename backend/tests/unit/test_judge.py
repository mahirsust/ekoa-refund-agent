import json

import pytest

from app.core.config import Settings
from app.eval.judge import (
    Statement,
    faithfulness_score,
    judge_accuracy,
    judge_faithfulness,
    judge_item,
    judge_relevancy,
)
from app.llm.fake import FakeChat, FakeEmbedder

pytestmark = pytest.mark.unit

SOURCES = [
    "refund-policy v3 §2.1\nCustomers may request a refund within 30 days of the delivery date.",
    "refund-policy v3 §2.4\nCard refunds usually appear within 5 to 10 business days.",
]
ANSWER = "Customers have 30 days from delivery to ask for a refund [1]."
REFERENCE = "30 days from the delivery date (Refund Policy §2.1)."


def statements(*supported: bool) -> str:
    return json.dumps(
        {"statements": [{"statement": f"s{n}", "supported": s} for n, s in enumerate(supported)]}
    )


def rating(r: int) -> str:
    return json.dumps({"rating": r})


def questions(*qs: str) -> str:
    return json.dumps({"questions": list(qs)})


def user_message(call: tuple[list[dict[str, str]], object]) -> str:
    messages, _ = call
    return next(m["content"] for m in messages if m["role"] == "user")


def test_faithfulness_score() -> None:
    found = [Statement(statement="a", supported=True), Statement(statement="b", supported=True)]
    found.append(Statement(statement="c", supported=False))
    assert faithfulness_score(found) == pytest.approx(2 / 3)


def test_faithfulness_sends_sources_and_schema() -> None:
    judge = FakeChat([statements(True)])

    result = judge_faithfulness(judge, ANSWER, SOURCES)

    assert result == [Statement(statement="s0", supported=True)]
    (call,) = judge.calls
    text = user_message(call)
    assert ANSWER in text
    assert all(source in text for source in SOURCES)
    assert call[1] is not None  # a JSON schema is sent


def test_faithfulness_retries_once_then_none() -> None:
    judge = FakeChat(["not json", '{"statements": []}'])

    assert judge_faithfulness(judge, ANSWER, SOURCES) is None
    assert len(judge.calls) == 2


def test_faithfulness_recovers_on_retry() -> None:
    judge = FakeChat(["not json", statements(True, False)])

    result = judge_faithfulness(judge, ANSWER, SOURCES)

    assert result is not None
    assert [s.supported for s in result] == [True, False]


def test_accuracy_averages_two_swapped_ratings() -> None:
    judge = FakeChat([rating(2), rating(1)])

    assert judge_accuracy(judge, "How long?", ANSWER, REFERENCE) == 0.75
    first, second = (user_message(c) for c in judge.calls)
    assert first.index(ANSWER) < first.index(REFERENCE)
    assert second.index(REFERENCE) < second.index(ANSWER)


def test_accuracy_rejects_out_of_range_rating() -> None:
    judge = FakeChat([rating(3), rating(3)])

    assert judge_accuracy(judge, "How long?", ANSWER, REFERENCE) is None


def test_accuracy_none_when_second_rating_fails() -> None:
    judge = FakeChat([rating(2), "nope", "nope"])

    assert judge_accuracy(judge, "How long?", ANSWER, REFERENCE) is None


def test_relevancy_identical_questions_score_1() -> None:
    q = "How long do customers have to request a refund?"
    judge = FakeChat([questions(q, q, q)])

    assert judge_relevancy(judge, FakeEmbedder(), q, ANSWER) == pytest.approx(1.0, abs=1e-6)


def test_relevancy_needs_exactly_three() -> None:
    judge = FakeChat([questions("a", "b"), questions("a", "b")])

    assert judge_relevancy(judge, FakeEmbedder(), "q", ANSWER) is None


def test_judge_item_call_order_and_missing() -> None:
    q = "How long do customers have to request a refund?"
    # faithfulness, then accuracy fails twice on its first rating, then relevancy
    judge = FakeChat([statements(True), "bad", "bad", questions(q, q, q)])

    scores = judge_item(judge, FakeEmbedder(), q, ANSWER, REFERENCE, SOURCES)

    assert scores.faithfulness == 1.0
    assert scores.statements == [Statement(statement="s0", supported=True)]
    assert scores.answer_accuracy is None
    assert scores.response_relevancy == pytest.approx(1.0, abs=1e-6)
    assert len(judge.calls) == 4


def test_judge_defaults() -> None:
    assert Settings(jwt_secret="x" * 32).judge_model == "llama3.1:8b"
