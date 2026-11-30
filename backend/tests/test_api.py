"""API-level tests: health endpoint, request IDs and the error envelope."""

from fastapi.testclient import TestClient

from app import __version__
from app.core.exceptions import FileTooLargeError


def test_health_ok(client, settings):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "version": __version__,
        "environment": "test",
        "components": {
            "database": "ok",
            "vector_store": "ok",
            "llm": "not_configured",
            "embedding_model": "not_loaded",
        },
    }
    # Startup created the data folders inside the temp dir.
    assert settings.storage_dir.is_dir()
    assert settings.sqlite_path.is_file()


def test_health_degraded_when_database_missing(client, settings):
    settings.sqlite_path.unlink()
    body = client.get("/api/health").json()
    assert body["status"] == "degraded"
    assert body["components"]["database"] == "error"


def test_request_id_is_generated_and_returned(client):
    response = client.get("/api/health")
    assert len(response.headers["X-Request-ID"]) == 12


def test_valid_client_request_id_is_reused(client):
    response = client.get("/api/health", headers={"X-Request-ID": "trace-abc_123"})
    assert response.headers["X-Request-ID"] == "trace-abc_123"


def test_malicious_request_id_is_replaced(client):
    response = client.get("/api/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert response.headers["X-Request-ID"] != "bad id\nwith newline"


def test_unknown_route_uses_error_envelope(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "NOT_FOUND"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_app_error_is_mapped_to_status_and_code(app):
    @app.get("/api/_test/app-error")
    def raise_app_error():
        raise FileTooLargeError("File exceeds the 25 MB limit.")

    with TestClient(app) as client:
        response = client.get("/api/_test/app-error")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert response.json()["error"]["message"] == "File exceeds the 25 MB limit."


def test_validation_error_uses_error_envelope(app):
    @app.get("/api/_test/validate")
    def needs_int(n: int):
        return {"n": n}

    with TestClient(app) as client:
        response = client.get("/api/_test/validate", params={"n": "abc"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["details"][0]["loc"] == ["query", "n"]


def test_unexpected_exception_returns_generic_500(app):
    @app.get("/api/_test/crash")
    def crash():
        raise RuntimeError("secret internal detail")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/_test/crash")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "secret internal detail" not in response.text  # details stay in the logs


def test_cors_allows_configured_frontend(client):
    response = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
