"""Fixed demo users. Demo only: login is username-only, with no password.
Postgres-backed users arrive in slice 2."""

from collections.abc import Mapping
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict

from app.core.roles import Role


class User(BaseModel):
    model_config = ConfigDict(frozen=True)

    username: str
    display_name: str
    role: Role


DEMO_USERS: Mapping[str, User] = MappingProxyType(
    {
        "employee": User(username="employee", display_name="Employee", role="employee"),
        "support_agent": User(
            username="support_agent", display_name="Support agent", role="support_agent"
        ),
        "finance_manager": User(
            username="finance_manager", display_name="Finance manager", role="finance_manager"
        ),
        "admin": User(username="admin", display_name="Admin", role="admin"),
    }
)
