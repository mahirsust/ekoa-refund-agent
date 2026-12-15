from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, StringConstraints

from app.agent.graph import AgentGraph, run_agent
from app.agent.state import Intent
from app.api.deps import get_agent
from app.core.security import CurrentUser
from app.rag.generator import Citation

router = APIRouter(tags=["chat"])

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ChatRequest(BaseModel):
    question: Question


class ChatResponse(BaseModel):
    answer: str
    declined: bool
    intent: Intent
    citations: list[Citation]


@router.post("/chat")
def chat(
    body: ChatRequest,
    user: CurrentUser,
    agent: Annotated[AgentGraph, Depends(get_agent)],
) -> ChatResponse:
    # The role always comes from the verified token, never from the request body.
    state = run_agent(agent, body.question, user.role)
    answer = state["answer"]
    intent = state["intent"]
    if answer is None or intent is None:  # the graph always sets both before END
        raise RuntimeError("agent finished without an answer")
    return ChatResponse(
        answer=answer.text,
        declined=answer.declined,
        intent=intent,
        citations=answer.citations,
    )
