from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel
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


def upsert_chunks(client: QdrantClient, name: str, chunks: list[Chunk], embedder: Embedder) -> int:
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


def delete_stale_chunks(
    client: QdrantClient, name: str, doc_id: str, version: str, keep_ids: list[str]
) -> None:
    """Delete chunks of this (doc_id, version) that the latest upload no longer contains.

    Re-uploading a version replaces it; without this, a clause cut from the file would
    stay searchable with its old allowed_roles.
    """
    stale = models.Filter(
        must=[
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            models.FieldCondition(key="version", match=models.MatchValue(value=version)),
        ],
        must_not=[models.HasIdCondition(has_id=list(keep_ids))],
    )
    with qdrant_errors():
        client.delete(name, points_selector=models.FilterSelector(filter=stale), wait=True)


def retire_other_versions(client: QdrantClient, name: str, doc_id: str, keep_version: str) -> int:
    """Mark every current chunk of `doc_id` from another version as not current."""
    stale = models.Filter(
        must=[
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            models.FieldCondition(key="is_current", match=models.MatchValue(value=True)),
        ],
        must_not=[
            models.FieldCondition(key="version", match=models.MatchValue(value=keep_version))
        ],
    )
    with qdrant_errors():
        count = client.count(name, count_filter=stale, exact=True).count
        if count:
            client.set_payload(name, payload={"is_current": False}, points=stale, wait=True)
    return count


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    version: str
    is_current: bool
    allowed_roles: list[str]
    chunk_count: int


_SUMMARY_FIELDS = ["doc_id", "title", "version", "is_current", "allowed_roles"]


def list_documents(client: QdrantClient, name: str) -> list[DocumentSummary]:
    """One row per (doc_id, version), aggregated from chunk payloads."""
    summaries: dict[tuple[str, str], DocumentSummary] = {}
    with qdrant_errors():
        if not client.collection_exists(name):
            return []
        offset: models.ExtendedPointId | None = None
        while True:
            points, offset = client.scroll(
                name, limit=256, offset=offset, with_payload=_SUMMARY_FIELDS, with_vectors=False
            )
            for point in points:
                p = point.payload or {}
                key = (p["doc_id"], p["version"])
                if key in summaries:
                    summaries[key].chunk_count += 1
                else:
                    summaries[key] = DocumentSummary(
                        doc_id=p["doc_id"],
                        title=p["title"],
                        version=p["version"],
                        is_current=p["is_current"],
                        allowed_roles=p["allowed_roles"],
                        chunk_count=1,
                    )
            if offset is None:
                break
    return [summaries[k] for k in sorted(summaries)]
