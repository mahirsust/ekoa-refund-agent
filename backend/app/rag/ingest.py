"""Index policy PDFs into Qdrant.

CLI: uv run python -m app.rag.ingest [--reset] <file.pdf>...
"""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel
from qdrant_client import QdrantClient

from app.llm.base import Embedder
from app.rag.chunking import chunk_parsed
from app.rag.pdf_parser import parse_pdf
from app.rag.qdrant_store import (
    delete_stale_chunks,
    ensure_collection,
    qdrant_errors,
    retire_other_versions,
    upsert_chunks,
)


class IngestResult(BaseModel):
    doc_id: str
    version: str
    chunks_indexed: int


def ingest_pdf(client: QdrantClient, name: str, embedder: Embedder, data: bytes) -> IngestResult:
    chunks = chunk_parsed(parse_pdf(data))
    if not chunks:
        raise ValueError("document has no clauses to index")
    doc_id, version = chunks[0].doc_id, chunks[0].version
    ensure_collection(client, name, embedder.dim)
    count = upsert_chunks(client, name, chunks, embedder)
    delete_stale_chunks(client, name, doc_id, version, [c.chunk_id for c in chunks])
    if chunks[0].is_current:
        retire_other_versions(client, name, doc_id, version)
    return IngestResult(doc_id=doc_id, version=version, chunks_indexed=count)


def main(argv: list[str]) -> int:
    from app.core import config
    from app.llm.factory import get_embedder

    parser = argparse.ArgumentParser(prog="python -m app.rag.ingest")
    parser.add_argument("--reset", action="store_true", help="delete the collection first")
    parser.add_argument("paths", nargs="+", type=Path, metavar="file.pdf")
    args = parser.parse_args(argv)

    settings = config.get_settings()
    client = QdrantClient(url=settings.qdrant_url)
    embedder = get_embedder(settings)
    if args.reset:
        with qdrant_errors():
            if client.collection_exists(settings.collection):
                client.delete_collection(settings.collection)
        print(f"Deleted collection {settings.collection}")

    failed = False
    for path in args.paths:
        try:
            result = ingest_pdf(client, settings.collection, embedder, path.read_bytes())
        except (OSError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"Indexed {result.chunks_indexed} chunks from {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
