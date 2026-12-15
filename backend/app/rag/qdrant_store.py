from collections.abc import Iterator
from contextlib import contextmanager

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.errors import UpstreamUnavailable
from app.llm.base import Embedder
from app.rag.models import Chunk

DENSE = "dense"
SPARSE = "bm25"
BM25_MODEL = "Qdrant/bm25"

_PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "allowed_roles": models.PayloadSchemaType.KEYWORD,
    "department": models.PayloadSchemaType.KEYWORD,
    "is_current": models.PayloadSchemaType.BOOL,
    "doc_id": models.PayloadSchemaType.KEYWORD,
}


@contextmanager
def qdrant_errors() -> Iterator[None]:
    """Turn 'cannot reach Qdrant' into UpstreamUnavailable("qdrant")."""
    try:
        yield
    except ResponseHandlingException as exc:
        raise UpstreamUnavailable("qdrant") from exc


def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    with qdrant_errors():
        if client.collection_exists(name):
            return
        client.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field, schema in _PAYLOAD_INDEXES.items():
            client.create_payload_index(name, field_name=field, field_schema=schema)


def upsert_chunks(
    client: QdrantClient, name: str, chunks: list[Chunk], embedder: Embedder
) -> int:
    if not chunks:
        return 0
    dense = embedder.embed([c.embed_text for c in chunks])
    points = [
        models.PointStruct(
            id=chunk.chunk_id,
            vector={
                DENSE: vector,
                SPARSE: models.Document(text=chunk.embed_text, model=BM25_MODEL),
            },
            payload=chunk.model_dump(),
        )
        for chunk, vector in zip(chunks, dense, strict=True)
    ]
    with qdrant_errors():
        client.upsert(name, points=points, wait=True)
    return len(points)
