import os
import uuid
from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

# Set before any app module reads Settings: tests never call real Ollama.
os.environ["JWT_SECRET"] = "test-secret-test-secret-test-secret"
os.environ["LLM_PROVIDER"] = "fake"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")


@pytest.fixture
def qdrant() -> Iterator[QdrantClient]:
    client = QdrantClient(url=QDRANT_URL)
    yield client
    client.close()


@pytest.fixture
def collection(qdrant: QdrantClient) -> Iterator[str]:
    """A unique collection name per test, deleted afterwards."""
    name = f"test_{uuid.uuid4().hex[:12]}"
    yield name
    if qdrant.collection_exists(name):
        qdrant.delete_collection(name)
