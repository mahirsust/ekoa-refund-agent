"""Cross-encoder reranking of the fused candidates (retrieval mode `rrf_rerank`)."""

from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """One score per text, higher is more relevant."""
        ...


class FastembedReranker:
    """fastembed's ONNX cross-encoder on CPU. The model loads on first use, so building the
    app does not download or load it unless a reranked query is actually made."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: TextCrossEncoder | None = None

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            self._model = TextCrossEncoder(self._model_name)
        return [float(score) for score in self._model.rerank(query, texts)]
