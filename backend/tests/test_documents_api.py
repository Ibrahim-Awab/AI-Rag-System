"""End-to-end tests for the document endpoints (Phase C)."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.database import get_connection, init_db
from app.db.repositories import DocumentRepository
from app.main import create_app
from tests.sample_files import SAMPLES, make_pdf, make_txt

UPLOAD = "/api/documents/upload"


def upload(client, filename: str, content: bytes, content_type: str = "application/octet-stream"):
    return client.post(UPLOAD, files={"file": (filename, content, content_type)})


@pytest.mark.parametrize("file_type", list(SAMPLES))
def test_upload_each_supported_type(client, settings, file_type):
    content = SAMPLES[file_type]()  # generate once: PDF/DOCX embed timestamps, so bytes differ per call
    response = upload(client, f"sample.{file_type}", content)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["filename"] == f"sample.{file_type}"
    assert body["file_type"] == file_type
    assert body["status"] == "processing"  # the response is sent before processing runs
    # Stored under a server-generated name, never the user's filename.
    stored = settings.storage_dir / f"{body['id']}.{file_type}"
    assert stored.read_bytes() == content


def test_background_processing_ends_in_a_final_status(client):
    doc_id = upload(client, "a.txt", make_txt()).json()["id"]
    # TestClient runs background tasks before returning, so processing is done.
    doc = client.get(f"/api/documents/{doc_id}").json()
    assert doc["status"] == "failed"
    assert "Phase G" in doc["error_message"]  # extract + chunk + embed worked; vector store comes next


def test_unreadable_document_fails_with_extraction_error(client):
    # Valid PDF signature, but every page is blank -> treated as a scanned PDF.
    import pymupdf
    blank = pymupdf.open()
    blank.new_page()
    doc_id = upload(client, "scan.pdf", blank.tobytes()).json()["id"]
    doc = client.get(f"/api/documents/{doc_id}").json()
    assert doc["status"] == "failed"
    assert "scanned" in doc["error_message"]


def test_internal_fields_are_not_exposed(client):
    body = upload(client, "a.txt", make_txt()).json()
    assert "stored_path" not in body
    assert "content_hash" not in body


def test_list_documents_newest_first(client):
    first = upload(client, "first.txt", make_txt("one")).json()["id"]
    second = upload(client, "second.txt", make_txt("two")).json()["id"]
    ids = [d["id"] for d in client.get("/api/documents").json()]
    assert ids == [second, first]


def test_get_unknown_document_returns_404(client):
    response = client.get("/api/documents/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_delete_removes_file_and_record(client, settings):
    doc_id = upload(client, "a.pdf", make_pdf()).json()["id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert list(settings.storage_dir.iterdir()) == []
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_duplicate_upload_is_rejected(client):
    first = upload(client, "a.txt", make_txt("same content")).json()
    response = upload(client, "renamed.txt", make_txt("same content"))
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "DUPLICATE_DOCUMENT"
    assert error["details"]["document_id"] == first["id"]


def test_same_file_can_be_uploaded_again_after_delete(client):
    doc_id = upload(client, "a.txt", make_txt("x")).json()["id"]
    client.delete(f"/api/documents/{doc_id}")
    assert upload(client, "a.txt", make_txt("x")).status_code == 201


def test_unsupported_extension(client, settings):
    response = upload(client, "virus.exe", b"MZ\x90\x00")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_FILE"
    assert list(settings.storage_dir.iterdir()) == []


def test_mismatched_content_leaves_no_files(client, settings):
    response = upload(client, "fake.pdf", b"not really a pdf", "application/pdf")  # MIME header is ignored
    assert response.status_code == 415
    assert list(settings.storage_dir.iterdir()) == []


def test_empty_file(client):
    response = upload(client, "empty.txt", b"")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "EMPTY_FILE"


def test_missing_file_field_is_a_validation_error(client):
    response = client.post(UPLOAD, data={"not_file": "x"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_path_traversal_filename_is_neutralised(client, settings):
    body = upload(client, "../../../../etc/evil.txt", make_txt("x")).json()
    assert body["filename"] == "evil.txt"
    files = list(settings.storage_dir.iterdir())
    assert files == [settings.storage_dir / f"{body['id']}.txt"]


@pytest.fixture
def small_limit_client(tmp_path):
    settings = Settings(
        _env_file=None, app_env="test", log_level="WARNING", openai_api_key="",
        storage_dir=tmp_path / "storage", chroma_dir=tmp_path / "chroma",
        sqlite_path=tmp_path / "app.db", max_upload_size_mb=1, embedding_preload=False,
    )
    with TestClient(create_app(settings)) as client:
        yield client, settings


def test_file_over_limit_is_rejected(small_limit_client):
    client, settings = small_limit_client
    # 1.5 MB: passes the Content-Length pre-check (limit + 1 MB multipart allowance)
    # and is caught by the counted copy.
    response = upload(client, "big.txt", b"a" * int(1.5 * 1024 * 1024))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert list(settings.storage_dir.iterdir()) == []


def test_huge_request_rejected_before_body_is_read(small_limit_client):
    client, _ = small_limit_client
    response = upload(client, "huge.txt", b"a" * (3 * 1024 * 1024))
    assert response.status_code == 413
    assert response.headers["X-Request-ID"]  # still went through the request-context middleware


def test_startup_marks_interrupted_documents_as_failed(settings):
    # Simulate a document left in "processing" by a crashed server.
    init_db(settings.sqlite_path)
    conn = get_connection(settings.sqlite_path)
    DocumentRepository(conn).create(
        document_id="d1", filename="a.txt", stored_path="d1.txt",
        file_type="txt", size_bytes=1, content_hash="h",
    )
    conn.close()

    with TestClient(create_app(settings)) as client:
        doc = client.get("/api/documents/d1").json()
    assert doc["status"] == "failed"
    assert "interrupted" in doc["error_message"]
