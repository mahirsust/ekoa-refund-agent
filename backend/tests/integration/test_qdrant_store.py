from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.llm.fake import FakeEmbedder
from app.rag.chunking import chunk_document
from app.rag.ingest import ingest_markdown
from app.rag.models import Chunk
from app.rag.qdrant_store import ensure_collection

MINI = (Path(__file__).parent.parent / "fixtures" / "mini_policy.md").read_text(encoding="utf-8")

pytestmark = pytest.mark.integration


def test_ensure_collection_idempotent(qdrant: QdrantClient, collection: str) -> None:
    ensure_collection(qdrant, collection, 1024)
    ensure_collection(qdrant, collection, 1024)

    info = qdrant.get_collection(collection)
    assert isinstance(info.config.params.vectors, dict)
    assert "dense" in info.config.params.vectors
    assert info.config.params.vectors["dense"].size == 1024
    assert info.config.params.sparse_vectors is not None
    assert "bm25" in info.config.params.sparse_vectors


def test_reingest_is_idempotent(qdrant: QdrantClient, collection: str) -> None:
    embedder = FakeEmbedder()

    first = ingest_markdown(qdrant, collection, embedder, MINI)
    ingest_markdown(qdrant, collection, embedder, MINI)

    assert (first.doc_id, first.version, first.chunks_indexed) == ("refund-policy", "v3", 3)
    assert qdrant.count(collection, exact=True).count == 3


def test_payload_roundtrip(qdrant: QdrantClient, collection: str) -> None:
    ingest_markdown(qdrant, collection, FakeEmbedder(), MINI)
    expected = {c.chunk_id: c for c in chunk_document(MINI)}

    points, _ = qdrant.scroll(collection, limit=10, with_payload=True)

    assert len(points) == 3
    for p in points:
        assert Chunk.model_validate(p.payload) == expected[str(p.id)]
