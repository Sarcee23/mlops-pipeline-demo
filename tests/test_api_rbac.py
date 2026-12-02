import os
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient

from src.api import app


VALID_REQUEST = {
    "date": "2017-08-16",
    "store_nbr": 1,
    "family": "AUTOMOTIVE",
    "onpromotion": 0,
    "city": "Quito",
    "state": "Pichincha",
    "type": "D",
    "cluster": 13,
    "is_holiday": 0,
    "sales_history": [100.0] * 28,
}


@pytest.fixture
def client() -> TestClient:
    os.environ["JWT_SECRET_KEY"] = "test-only-secret"
    os.environ["APP_ENV"] = "test"
    with TestClient(app) as test_client:
        yield test_client


def make_token(role: str = "viewer", allowed_stores: list[int] | None = None, expired: bool = False) -> str:
    payload = {
        "sub": "test",
        "role": role,
        "exp": datetime.now(timezone.utc) - timedelta(minutes=1) if expired
        else datetime.now(timezone.utc) + timedelta(minutes=30),
    }
    if allowed_stores is not None:
        payload["allowed_stores"] = allowed_stores
    return jwt.encode(payload, "test-only-secret", algorithm="HS256")


@pytest.mark.parametrize("role", ["viewer", "admin"])
def test_valid_roles_return_200(client: TestClient, role: str) -> None:
    response = client.post(
        "/predict",
        json=VALID_REQUEST,
        headers={"Authorization": f"Bearer {make_token(role)}"},
    )
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], (int, float))
    assert isinstance(body["recommended_inventory"], (int, float))


def test_missing_bad_and_expired_tokens_return_401(client: TestClient) -> None:
    assert client.post("/predict", json=VALID_REQUEST).status_code == 401
    assert client.post(
        "/predict", json=VALID_REQUEST,
        headers={"Authorization": "Bearer bad-token"},
    ).status_code == 401
    assert client.post(
        "/predict", json=VALID_REQUEST,
        headers={"Authorization": f"Bearer {make_token(expired=True)}"},
    ).status_code == 401


def test_guest_and_store_scope_return_403(client: TestClient) -> None:
    assert client.post(
        "/predict", json=VALID_REQUEST,
        headers={"Authorization": f"Bearer {make_token('guest')}"},
    ).status_code == 403
    assert client.post(
        "/predict", json=VALID_REQUEST,
        headers={"Authorization": f"Bearer {make_token('viewer', [2])}"},
    ).status_code == 403


@pytest.mark.parametrize("payload", [
    {},
    {**VALID_REQUEST, "store_nbr": "not-an-int"},
    {**VALID_REQUEST, "sales_history": [100.0] * 27},
])
def test_invalid_payload_returns_422(client: TestClient, payload: dict) -> None:
    response = client.post(
        "/predict",
        json=payload,
        headers={"Authorization": f"Bearer {make_token()}"},
    )
    assert response.status_code == 422


def test_health(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
