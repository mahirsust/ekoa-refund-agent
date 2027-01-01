import pytest

from app.llm.fake import FakeReranker
from app.rag import reranker as reranker_module
from app.rag.reranker import FastembedReranker

pytestmark = pytest.mark.unit


def test_fastembed_reranker_loads_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("model load")

    monkeypatch.setattr(reranker_module, "TextCrossEncoder", refuse)
    r = FastembedReranker("BAAI/bge-reranker-v2-m3-int8")  # no load yet

    with pytest.raises(RuntimeError, match="model load"):
        r.rerank("q", ["text"])


def test_fake_reranker_scores_word_overlap() -> None:
    assert FakeReranker().rerank("refund window", ["refund window is 30 days", "shipping"]) == [
        2.0,
        0.0,
    ]
