import math

import pytest

from app.llm.fake import FakeChat, FakeEmbedder

pytestmark = pytest.mark.unit


def test_fake_embedder_deterministic() -> None:
    embedder = FakeEmbedder()

    a1, a2, b = embedder.embed(["refund window", "refund window", "chargeback"])

    assert a1 == a2
    assert a1 != b
    assert len(a1) == 1024 == embedder.dim
    assert math.isclose(math.sqrt(sum(x * x for x in a1)), 1.0, rel_tol=1e-9)


def test_fake_chat_scripted() -> None:
    chat = FakeChat(["a", "b"])
    messages = [{"role": "user", "content": "hi"}]

    assert chat.complete(messages) == "a"
    assert chat.complete(messages, json_schema={"type": "object"}) == "b"
    assert len(chat.calls) == 2
    with pytest.raises(AssertionError):
        chat.complete(messages)
