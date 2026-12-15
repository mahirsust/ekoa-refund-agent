from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes import Retrieve, action_stub_answer, classify_intent
from app.agent.state import AgentState
from app.llm.base import ChatModel
from app.rag.generator import generate_answer

RECURSION_LIMIT = 12

AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_graph(chat: ChatModel, retrieve: Retrieve) -> AgentGraph:
    """START → classify → (retrieve → answer | action_stub) → END."""

    def classify(state: AgentState) -> dict[str, Any]:
        return {"intent": classify_intent(chat, state["question"])}

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        return {"chunks": retrieve(state["question"], state["role"])}

    def answer(state: AgentState) -> dict[str, Any]:
        return {"answer": generate_answer(chat, state["question"], state["chunks"])}

    def action_stub(state: AgentState) -> dict[str, Any]:
        return {"answer": action_stub_answer()}

    def route(state: AgentState) -> str:
        return "action_stub" if state["intent"] == "action" else "retrieve"

    builder = StateGraph(AgentState)
    builder.add_node("classify", classify)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("answer", answer)
    builder.add_node("action_stub", action_stub)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, ["retrieve", "action_stub"])
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    builder.add_edge("action_stub", END)
    return builder.compile()


def run_agent(graph: AgentGraph, question: str, role: str) -> AgentState:
    initial: AgentState = {
        "question": question,
        "role": role,
        "intent": None,
        "chunks": [],
        "answer": None,
    }
    result = graph.invoke(initial, config={"recursion_limit": RECURSION_LIMIT})
    return cast(AgentState, result)
