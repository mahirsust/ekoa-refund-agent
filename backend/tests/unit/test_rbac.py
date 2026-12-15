import pytest
from fastapi import HTTPException

from app.core.security import require_role
from app.core.users import DEMO_USERS

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("username", "allowed"),
    [
        ("employee", False),
        ("support_agent", False),
        ("finance_manager", False),
        ("admin", True),
    ],
)
def test_require_role(username: str, allowed: bool) -> None:
    check = require_role("admin")
    user = DEMO_USERS[username]

    if allowed:
        assert check(user) == user
    else:
        with pytest.raises(HTTPException) as exc:
            check(user)
        assert exc.value.status_code == 403


def test_require_role_accepts_any_listed_role() -> None:
    check = require_role("finance_manager", "admin")

    assert check(DEMO_USERS["finance_manager"]) == DEMO_USERS["finance_manager"]
    with pytest.raises(HTTPException):
        check(DEMO_USERS["support_agent"])


def test_demo_users_are_immutable() -> None:
    with pytest.raises(TypeError):
        DEMO_USERS["mallory"] = DEMO_USERS["admin"]  # type: ignore[index]
