"""Index Markdown policy documents into Qdrant.

CLI: uv run python -m app.rag.ingest <path>...
"""

import sys
from pathlib import Path

from pydantic import BaseModel
from qdrant_client import QdrantClient

from app.llm.base import Embedder
from app.rag.chunking import chunk_document
from app.rag.qdrant_store import (
    delete_stale_chunks,
    ensure_collection,
    retire_other_versions,
    upsert_chunks,
)


class IngestResult(BaseModel):
    doc_id: str
    version: str
    chunks_indexed: int


def ingest_markdown(
    client: QdrantClient, name: str, embedder: Embedder, markdown: str
) -> IngestResult:
    chunks = chunk_document(markdown)
    if not chunks:
        raise ValueError("document has no '###' clauses to index")
    doc_id, version = chunks[0].doc_id, chunks[0].version
    ensure_collection(client, name, embedder.dim)
    count = upsert_chunks(client, name, chunks, embedder)
    delete_stale_chunks(client, name, doc_id, version, [c.chunk_id for c in chunks])
    if chunks[0].is_current:
        retire_other_versions(client, name, doc_id, version)
    return IngestResult(doc_id=doc_id, version=version, chunks_indexed=count)


def main(argv: list[str]) -> int:
    from app.core.config import get_settings
    from app.llm.factory import get_embedder

    if not argv:
        print("usage: python -m app.rag.ingest <path>...", file=sys.stderr)
        return 2
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url)
    embedder = get_embedder(settings)
    for path in argv:
        result = ingest_markdown(
            client, settings.collection, embedder, Path(path).read_text(encoding="utf-8")
        )
        print(f"Indexed {result.chunks_indexed} chunks from {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
