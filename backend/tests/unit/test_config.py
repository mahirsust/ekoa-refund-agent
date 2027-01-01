import pytest
from pydantic import ValidationError

from app.core.config import Settings

pytestmark = pytest.mark.unit


def test_short_jwt_secret_rejected() -> None:
    with pytest.raises(ValidationError, match="jwt_secret"):
        Settings(jwt_secret="change-me")


def test_long_jwt_secret_accepted() -> None:
    assert Settings(jwt_secret="x" * 32).jwt_secret == "x" * 32


def test_retrieval_defaults() -> None:
    s = Settings(jwt_secret="x" * 32)
    assert s.retrieval_mode == "rrf"
    assert s.reranker_model == "BAAI/bge-reranker-v2-m3-int8"


def test_unknown_retrieval_mode_rejected() -> None:
    with pytest.raises(ValidationError, match="retrieval_mode"):
        Settings(jwt_secret="x" * 32, retrieval_mode="bogus")  # type: ignore[arg-type]
