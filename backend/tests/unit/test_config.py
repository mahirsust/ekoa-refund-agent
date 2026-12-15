import pytest
from pydantic import ValidationError

from app.core.config import Settings

pytestmark = pytest.mark.unit


def test_short_jwt_secret_rejected() -> None:
    with pytest.raises(ValidationError, match="jwt_secret"):
        Settings(jwt_secret="change-me")


def test_long_jwt_secret_accepted() -> None:
    assert Settings(jwt_secret="x" * 32).jwt_secret == "x" * 32
