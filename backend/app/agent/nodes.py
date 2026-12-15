"""Graph node logic. No module-level mutable state: everything lives in AgentState
or in the closures `build_graph` creates."""

import json
from collections.abc import Callable
from typing import Any

from app.agent.prompts import CLASSIFY_SYSTEM
from app.agent.state import Intent
from app.llm.base import ChatModel
from app.rag.generator import Answer
from app.rag.retriever import RetrievedChunk

ACTION_TEXT = "Refund actions aren't available yet. Ask me about the refund policy instead."

INTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"intent": {"enum": ["question", "action"]}},
    "required": ["intent"],
}

# (question, role) -> ranked chunks the role may see
Retrieve = Callable[[str, str], list[RetrievedChunk]]


def _parse_intent(reply: str) -> Intent | None:
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return None
    intent = data.get("intent") if isinstance(data, dict) else None
    if intent == "question":
        return "question"
    if intent == "action":
        return "action"
    return None


def classify_intent(chat: ChatModel, question: str) -> Intent:
    """Schema-constrained classification; invalid output → one retry → "question"."""
    messages = [
        {"role": "system", "content": CLASSIFY_SYSTEM},
        {"role": "user", "content": question},
    ]
    for _ in range(2):
        intent = _parse_intent(chat.complete(messages, json_schema=INTENT_SCHEMA))
        if intent is not None:
            return intent
    return "question"


def action_stub_answer() -> Answer:
    return Answer(text=ACTION_TEXT, citations=[], declined=False)
