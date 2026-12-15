from typing import Literal, get_args

Role = Literal["employee", "support_agent", "finance_manager", "admin"]
ROLES: tuple[Role, ...] = get_args(Role)
