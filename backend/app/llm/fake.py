"""Deterministic stand-ins for tests and `LLM_PROVIDER=fake`."""

import hashlib
import math
import random
import re
from typing import Any


class FakeEmbedder:
    """Same text → same unit vector, seeded from the SHA-256 of the text."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")
        rng = random.Random(seed)
        raw = [rng.gauss(0.0, 1.0) for _ in range(self.dim)]
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]


class FakeChat:
    """Returns scripted responses in order and records every call."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[dict[str, str]], dict[str, Any] | None]] = []

    def complete(
        self, messages: list[dict[str, str]], *, json_schema: dict[str, Any] | None = None
    ) -> str:
        self.calls.append((messages, json_schema))
        if not self._responses:
            raise AssertionError(f"FakeChat exhausted after {len(self.calls) - 1} responses")
        return self._responses.pop(0)


class FakeReranker:
    """Scores a text by how many distinct query words it contains; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        words = set(re.findall(r"\w+", query.lower()))
        return [float(len(words & set(re.findall(r"\w+", t.lower())))) for t in texts]
