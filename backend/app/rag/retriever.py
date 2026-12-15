from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.llm.base import Embedder
from app.rag.models import Chunk
from app.rag.qdrant_store import BM25_MODEL, DENSE, SPARSE, qdrant_errors


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def access_filter(role: str) -> models.Filter:
    """Only chunks the role may see, from current document versions."""
    return models.Filter(
        must=[
            models.FieldCondition(key="allowed_roles", match=models.MatchValue(value=role)),
            models.FieldCondition(key="is_current", match=models.MatchValue(value=True)),
        ]
    )


def hybrid_search(
    client: QdrantClient,
    name: str,
    embedder: Embedder,
    query: str,
    role: str,
    k: int = 5,
    prefetch_limit: int = 20,
) -> list[RetrievedChunk]:
    """Dense + BM25 prefetches fused with RRF, in one Qdrant request.

    The access filter sits inside each prefetch, never after fusion: filtering after
    fusion would let restricted chunks take top-k slots and then be dropped.
    """
    with qdrant_errors():
        if not client.collection_exists(name):
            return []  # nothing indexed yet: no sources, so the answer step declines
    allowed = access_filter(role)
    dense_vector = embedder.embed([query])[0]
    with qdrant_errors():
        response = client.query_points(
            name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector, using=DENSE, filter=allowed, limit=prefetch_limit
                ),
                models.Prefetch(
                    query=models.Document(text=query, model=BM25_MODEL),
                    using=SPARSE,
                    filter=allowed,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )
    return [
        RetrievedChunk(chunk=Chunk.model_validate(point.payload), score=point.score)
        for point in response.points
    ]
