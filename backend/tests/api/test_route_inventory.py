from collections.abc import Callable
from typing import Any

from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute, RouteContext, iter_route_contexts

from app.core.security import get_current_user
from app.main import create_app

PUBLIC = {"/api/health", "/api/auth/login"}


def _api_routes() -> list[RouteContext]:
    # FastAPI >= 0.16x keeps included routers nested; iter_route_contexts flattens them
    # and gives each route its effective path and dependant (router dependencies included).
    contexts = iter_route_contexts(create_app().routes)
    return [c for c in contexts if isinstance(c.original_route, APIRoute)]


def _calls(dependant: Dependant) -> set[Callable[..., Any]]:
    found: set[Callable[..., Any]] = set()
    for dep in dependant.dependencies:
        if dep.call is not None:
            found.add(dep.call)
        found |= _calls(dep)
    return found


def test_every_route_requires_auth() -> None:
    protected = [r for r in _api_routes() if r.path not in PUBLIC]

    assert protected, "expected at least one protected route"
    missing = [r.path for r in protected if get_current_user not in _calls(r.dependant)]
    assert missing == []


def test_public_allowlist_exists() -> None:
    paths = {r.path for r in _api_routes()}

    assert paths >= PUBLIC


def test_eval_routes_are_protected() -> None:
    paths = {r.path for r in _api_routes()}

    assert {"/api/eval/runs", "/api/eval/runs/{run_id}"} <= paths - PUBLIC
