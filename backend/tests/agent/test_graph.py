from pathlib import Path
from typing import Any

from app.agent.graph import build_graph, run_agent
from app.agent.nodes import ACTION_TEXT
from app.llm.fake import FakeChat
from app.rag.chunking import chunk_document
from app.rag.generator import DECLINE_TEXT
from app.rag.retriever import RetrievedChunk

MINI = (Path(__file__).parent.parent / "fixtures" / "mini_policy.md").read_text(encoding="utf-8")


class StubRetrieve:
    def __init__(self) -> None:
        evidence = next(c for c in chunk_document(MINI) if c.clause_id == "§3.4")
        self.result = [RetrievedChunk(chunk=evidence, score=1.0)]
        self.calls: list[tuple[str, str]] = []

    def __call__(self, question: str, role: str) -> list[RetrievedChunk]:
        self.calls.append((question, role))
        return self.result


def test_question_routes_to_answer() -> None:
    retrieve = StubRetrieve()
    graph = build_graph(FakeChat(['{"intent":"question"}', "Photo needed [1]."]), retrieve)

    state = run_agent(graph, "Do I need a photo?", "employee")

    assert state["intent"] == "question"
    assert state["answer"] is not None
    assert state["answer"].citations[0].n == 1
    assert state["answer"].citations[0].clause_id == "§3.4"
    assert retrieve.calls == [("Do I need a photo?", "employee")]


def test_action_routes_to_stub() -> None:
    retrieve = StubRetrieve()
    graph = build_graph(FakeChat(['{"intent":"action"}']), retrieve)

    state = run_agent(graph, "Create a refund for order 1234", "support_agent")

    assert state["intent"] == "action"
    assert state["answer"] is not None
    assert state["answer"].text == ACTION_TEXT
    assert state["answer"].declined is False
    assert state["answer"].citations == []
    assert retrieve.calls == []


def test_invalid_json_retries_then_defaults() -> None:
    chat = FakeChat(["nope", "still nope", "NOT_FOUND"])
    graph = build_graph(chat, StubRetrieve())

    state = run_agent(graph, "Do I need a photo?", "employee")

    assert state["intent"] == "question"
    assert state["answer"] is not None
    assert state["answer"].declined
    assert state["answer"].text == DECLINE_TEXT
    assert len(chat.calls) == 3


def test_classify_requests_json_schema() -> None:
    chat = FakeChat(['{"intent":"action"}'])

    run_agent(build_graph(chat, StubRetrieve()), "Refund order 1234", "employee")

    _, schema = chat.calls[0]
    assert schema is not None
    assert schema["properties"]["intent"]["enum"] == ["question", "action"]


def test_run_agent_sets_recursion_limit() -> None:
    class RecordingGraph:
        config: dict[str, Any] | None = None

        def invoke(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            self.config = config
            return state

    graph = RecordingGraph()

    run_agent(graph, "q", "employee")  # type: ignore[arg-type]

    assert graph.config is not None
    assert graph.config["recursion_limit"] == 12
