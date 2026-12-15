from typing import Any

import httpx
import ollama

from app.core.errors import UpstreamUnavailable

# Per-call output cap and context window for every Ollama chat call.
CHAT_OPTIONS: dict[str, Any] = {"num_predict": 800, "num_ctx": 8192}

# ollama raises the builtin ConnectionError when it cannot connect;
# timeouts and other transport failures surface as httpx errors.
_UNREACHABLE = (ConnectionError, httpx.TransportError)


class OllamaEmbedder:
    def __init__(self, host: str, model: str, dim: int) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.embed(model=self._model, input=texts)
        except _UNREACHABLE as exc:
            raise UpstreamUnavailable("ollama") from exc
        return [list(v) for v in response.embeddings]


class OllamaChat:
    def __init__(self, host: str, model: str) -> None:
        self._client = ollama.Client(host=host)
        self._model = model

    def complete(
        self, messages: list[dict[str, str]], *, json_schema: dict[str, Any] | None = None
    ) -> str:
        try:
            response = self._client.chat(
                model=self._model,
                messages=messages,
                format=json_schema,
                options=CHAT_OPTIONS,
            )
        except _UNREACHABLE as exc:
            raise UpstreamUnavailable("ollama") from exc
        return response.message.content or ""
