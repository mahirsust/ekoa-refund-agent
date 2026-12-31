import pytest
from qdrant_client import QdrantClient

from app.llm.fake import FakeEmbedder
from app.rag.ingest import ingest_pdf
from app.rag.models import Chunk
from app.rag.qdrant_store import ensure_collection
from tests.fixtures.policies import LONG_CLAUSE, MINI, chunks_of, pdf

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

    first = ingest_pdf(qdrant, collection, embedder, pdf(MINI))
    ingest_pdf(qdrant, collection, embedder, pdf(MINI))

    assert (first.doc_id, first.version, first.chunks_indexed) == ("refund-policy", "v3", 3)
    assert qdrant.count(collection, exact=True).count == 3


def test_payload_roundtrip(qdrant: QdrantClient, collection: str) -> None:
    ingest_pdf(qdrant, collection, FakeEmbedder(), pdf(MINI))
    expected = {c.chunk_id: c for c in chunks_of(MINI)}

    points, _ = qdrant.scroll(collection, limit=10, with_payload=True)

    assert len(points) == 3
    for p in points:
        assert Chunk.model_validate(p.payload) == expected[str(p.id)]


def test_pages_survive_payload(qdrant: QdrantClient, collection: str) -> None:
    ingest_pdf(qdrant, collection, FakeEmbedder(), pdf(LONG_CLAUSE))

    (point,), _ = qdrant.scroll(collection, limit=10, with_payload=True)

    assert point.payload is not None
    assert (point.payload["page_start"], point.payload["page_end"]) == (1, 2)
