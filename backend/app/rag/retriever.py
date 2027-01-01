from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.llm.base import Embedder
from app.rag.models import Chunk, RetrievalMode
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


_FUSION = {"rrf": models.Fusion.RRF, "dbsf": models.Fusion.DBSF}


def search(
    client: QdrantClient,
    name: str,
    embedder: Embedder,
    query: str,
    role: str,
    *,
    mode: RetrievalMode = "rrf",
    k: int = 5,
    prefetch_limit: int = 20,
) -> list[RetrievedChunk]:
    """Retrieve the top k chunks `role` may see, in one Qdrant request.

    `dense` and `bm25` run one query type alone; `rrf` and `dbsf` fuse a dense and a BM25
    prefetch. The access filter sits inside every query and prefetch, never after fusion:
    filtering afterwards would let restricted chunks take top-k slots and then be dropped.
    """
    if mode == "rrf_rerank":
        raise NotImplementedError("rrf_rerank needs a reranker")
    with qdrant_errors():
        if not client.collection_exists(name):
            return []  # nothing indexed yet: no sources, so the answer step declines
    allowed = access_filter(role)
    bm25_query = models.Document(text=query, model=BM25_MODEL)
    with qdrant_errors():
        if mode == "bm25":
            response = client.query_points(
                name, query=bm25_query, using=SPARSE, query_filter=allowed, limit=k,
                with_payload=True,
            )  # fmt: skip
        elif mode == "dense":
            response = client.query_points(
                name, query=embedder.embed([query])[0], using=DENSE, query_filter=allowed,
                limit=k, with_payload=True,
            )  # fmt: skip
        else:
            dense_vector = embedder.embed([query])[0]
            response = client.query_points(
                name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector, using=DENSE, filter=allowed, limit=prefetch_limit
                    ),
                    models.Prefetch(
                        query=bm25_query, using=SPARSE, filter=allowed, limit=prefetch_limit
                    ),
                ],
                query=models.FusionQuery(fusion=_FUSION[mode]),
                limit=k,
                with_payload=True,
            )
    return [
        RetrievedChunk(chunk=Chunk.model_validate(point.payload), score=point.score)
        for point in response.points
    ]
