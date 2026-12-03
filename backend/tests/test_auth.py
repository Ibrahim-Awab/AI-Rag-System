"""Demo login: password check, signed session cookie, protected API routes."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from app.services import auth_service

PASSWORD = "demo-pass"


@pytest.fixture
def protected_client(settings):
    protected = settings.model_copy(update={"demo_password": SecretStr(PASSWORD), "session_secret": SecretStr("k" * 32)})
    with TestClient(create_app(protected)) as client:
        yield client, protected


def test_login_disabled_by_default(client):
    # No DEMO_PASSWORD: everything is open, as in local development.
    assert client.get("/api/documents").status_code == 200
    assert client.get("/api/auth/check").status_code == 204


def test_api_requires_login(protected_client):
    client, _ = protected_client
    response = client.get("/api/documents")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"
    assert client.get("/api/auth/check").status_code == 401


def test_health_stays_public(protected_client):
    client, _ = protected_client
    assert client.get("/api/health").status_code == 200


def test_wrong_password_rejected(protected_client):
    client, _ = protected_client
    response = client.post("/api/auth/login", json={"password": "nope"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "INVALID_PASSWORD"
    assert auth_service.COOKIE_NAME not in response.cookies


def test_login_sets_cookie_that_unlocks_api(protected_client):
    client, _ = protected_client
    response = client.post("/api/auth/login", json={"password": PASSWORD})
    assert response.status_code == 204
    cookie_header = response.headers["set-cookie"]
    assert "HttpOnly" in cookie_header and "SameSite=lax" in cookie_header
    # TestClient keeps the cookie for later requests, like a browser.
    assert client.get("/api/auth/check").status_code == 204
    assert client.get("/api/documents").status_code == 200


def test_forged_or_tampered_cookie_rejected(protected_client):
    client, settings = protected_client
    token = auth_service.create_session_token(settings)
    expires, signature = token.split(".")
    for bad in ("garbage", f"{int(expires) + 999999}.{signature}", f"{expires}.{'0' * 64}"):
        client.cookies.set(auth_service.COOKIE_NAME, bad)
        assert client.get("/api/documents").status_code == 401, bad


def test_session_expires(protected_client):
    _, settings = protected_client
    token = auth_service.create_session_token(settings, now=1_000_000)
    assert auth_service.is_valid_session(token, settings, now=1_000_000 + 60)
    assert not auth_service.is_valid_session(token, settings, now=1_000_000 + settings.session_days * 86400 + 1)
