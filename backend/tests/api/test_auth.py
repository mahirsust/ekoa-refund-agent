import base64
import json
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import create_token
from app.core.users import DEMO_USERS
from app.main import create_app

ROLES = ["employee", "support_agent", "finance_manager", "admin"]


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _login(client: TestClient, username: str) -> str:
    response = client.post("/api/auth/login", json={"username": username})
    assert response.status_code == 200, response.text
    token: str = response.json()["access_token"]
    return token


def _me(client: TestClient, token: str) -> int:
    return client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code


@pytest.mark.parametrize("username", ROLES)
def test_login_each_demo_user(client: TestClient, username: str) -> None:
    response = client.post("/api/auth/login", json={"username": username})

    body = response.json()
    assert response.status_code == 200
    assert body["token_type"] == "bearer"
    assert body["user"]["role"] == username
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json() == DEMO_USERS[username].model_dump()


def test_unknown_user_401(client: TestClient) -> None:
    response = client.post("/api/auth/login", json={"username": "mallory"})

    assert response.status_code == 401


def test_missing_token_401(client: TestClient) -> None:
    assert client.get("/api/auth/me").status_code == 401


def test_malformed_token_401(client: TestClient) -> None:
    assert _me(client, "not-a-jwt") == 401


def test_tampered_token_401(client: TestClient) -> None:
    header, payload, signature = _login(client, "employee").split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims["role"] = "admin"
    forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()

    assert _me(client, f"{header}.{forged}.{signature}") == 401


def test_token_signed_with_other_secret_401(client: TestClient) -> None:
    claims = {"sub": "admin", "role": "admin", "exp": datetime.now(UTC) + timedelta(hours=1)}
    forged = jwt.encode(claims, "not-the-secret-not-the-secret-not-the-secret", algorithm="HS256")

    assert _me(client, forged) == 401


def test_expired_token_401(client: TestClient) -> None:
    token = create_token(
        DEMO_USERS["employee"], get_settings(), now=datetime.now(UTC) - timedelta(hours=9)
    )

    assert _me(client, token) == 401
