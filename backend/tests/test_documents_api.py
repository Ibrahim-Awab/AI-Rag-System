"""End-to-end tests for the document endpoints (Phase C)."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.database import get_connection, init_db
from app.db.repositories import DocumentRepository
from app.main import create_app
from app.core.exceptions import VectorStoreError
from app.services import vector_store_service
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


def test_background_processing_makes_document_ready(client, settings):
    doc_id = upload(client, "a.pdf", make_pdf(["Page one has enough text to index.", "Page two too, with text."])).json()["id"]
    # TestClient runs background tasks before returning, so processing is done.
    doc = client.get(f"/api/documents/{doc_id}").json()
    assert doc["status"] == "ready", doc["error_message"]
    assert doc["chunk_count"] == 2
    assert doc["page_count"] == 2
    assert doc["error_message"] is None
    assert vector_store_service.count(settings) == 2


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


def test_delete_removes_vectors_file_and_record(client, settings):
    doc_id = upload(client, "a.pdf", make_pdf()).json()["id"]
    assert vector_store_service.count(settings) == 1
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert vector_store_service.count(settings) == 0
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


# --- Phase G: chunks, re-processing, cleanup -------------------------------------------------

LONG_TEXT = " ".join(f"Sentence {i} explains part of the leave policy in some detail." for i in range(40))


def test_list_chunks_in_order(client):
    doc_id = upload(client, "policy.txt", make_txt(LONG_TEXT)).json()["id"]
    body = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert body["total"] == client.get(f"/api/documents/{doc_id}").json()["chunk_count"] > 1
    assert [c["chunk_index"] for c in body["chunks"]] == list(range(body["total"]))
    first = body["chunks"][0]
    assert first["id"] == f"{doc_id}_chunk_0"
    assert first["text"].startswith("Sentence 0")
    assert first["embedding_preview"] is None


def test_list_chunks_pagination_and_embedding_preview(client):
    doc_id = upload(client, "policy.txt", make_txt(LONG_TEXT)).json()["id"]
    body = client.get(f"/api/documents/{doc_id}/chunks", params={"limit": 1, "offset": 1, "include_embedding": True}).json()
    assert [c["chunk_index"] for c in body["chunks"]] == [1]
    assert body["chunks"][0]["embedding_dimensions"] == 384
    assert len(body["chunks"][0]["embedding_preview"]) == 8


def test_list_chunks_unknown_document(client):
    assert client.get("/api/documents/nope/chunks").status_code == 404


def test_reprocess_with_new_chunk_size_replaces_old_vectors(client, app, settings):
    settings.chunk_size, settings.chunk_overlap = 200, 20
    doc_id = upload(client, "policy.txt", make_txt(LONG_TEXT)).json()["id"]
    many = client.get(f"/api/documents/{doc_id}").json()["chunk_count"]

    settings.chunk_size, settings.chunk_overlap = 1500, 100
    response = client.post(f"/api/documents/{doc_id}/reprocess")
    assert response.status_code == 202
    assert response.json()["status"] == "processing"

    doc = client.get(f"/api/documents/{doc_id}").json()
    assert doc["status"] == "ready"
    assert doc["chunk_count"] < many
    # The old, extra chunks are gone — not left behind by upsert.
    assert vector_store_service.count(settings) == doc["chunk_count"]


def test_reprocess_retries_a_failed_document(client, fake_embedding_model, monkeypatch):
    original_encode = fake_embedding_model.encode
    monkeypatch.setattr(fake_embedding_model, "encode", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    doc_id = upload(client, "a.txt", make_txt("Some text to embed.")).json()["id"]
    assert client.get(f"/api/documents/{doc_id}").json()["status"] == "failed"

    monkeypatch.setattr(fake_embedding_model, "encode", original_encode)
    client.post(f"/api/documents/{doc_id}/reprocess")
    assert client.get(f"/api/documents/{doc_id}").json()["status"] == "ready"


def test_reprocess_while_processing_is_rejected(client, settings):
    doc_id = upload(client, "a.txt", make_txt("x y z")).json()["id"]
    conn = get_connection(settings.sqlite_path)
    DocumentRepository(conn).mark_processing(doc_id)
    conn.close()
    response = client.post(f"/api/documents/{doc_id}/reprocess")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_BUSY"


def test_reprocess_unknown_document(client):
    assert client.post("/api/documents/nope/reprocess").status_code == 404


def test_failure_after_partial_storage_leaves_no_vectors(client, settings, monkeypatch):
    original_add = vector_store_service.add_chunks

    def store_then_fail(chunks, embeddings, settings):
        original_add(chunks, embeddings, settings)
        raise VectorStoreError("disk full")

    monkeypatch.setattr(vector_store_service, "add_chunks", store_then_fail)
    doc_id = upload(client, "a.txt", make_txt("Some text to embed.")).json()["id"]
    doc = client.get(f"/api/documents/{doc_id}").json()
    assert doc["status"] == "failed"
    assert doc["error_message"] == "disk full"
    assert vector_store_service.count(settings) == 0


def test_delete_during_processing_leaves_no_orphan_vectors(client, settings, monkeypatch):
    original_add = vector_store_service.add_chunks

    def user_deletes_meanwhile(chunks, embeddings, settings):
        conn = get_connection(settings.sqlite_path)
        DocumentRepository(conn).delete(chunks[0].document_id)
        conn.close()
        return original_add(chunks, embeddings, settings)

    monkeypatch.setattr(vector_store_service, "add_chunks", user_deletes_meanwhile)
    upload(client, "a.txt", make_txt("Some text to embed."))
    assert vector_store_service.count(settings) == 0


def test_failed_vector_delete_keeps_the_document(client, settings, monkeypatch):
    doc_id = upload(client, "a.txt", make_txt("Some text to embed.")).json()["id"]

    def broken(document_id, settings):
        raise VectorStoreError()

    monkeypatch.setattr(vector_store_service, "delete_document_chunks", broken)
    assert client.delete(f"/api/documents/{doc_id}").status_code == 503
    assert client.get(f"/api/documents/{doc_id}").status_code == 200  # still there, user can retry


def test_dashboard_stats(client, fake_embedding_model, monkeypatch):
    empty = client.get("/api/documents/stats").json()
    assert empty["total_documents"] == 0 and empty["recent_activity"] == []

    ready = upload(client, "policy.txt", make_txt(LONG_TEXT)).json()["id"]
    monkeypatch.setattr(fake_embedding_model, "encode", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    upload(client, "broken.txt", make_txt("will fail to embed"))

    stats = client.get("/api/documents/stats").json()
    assert (stats["total_documents"], stats["ready_documents"], stats["failed_documents"]) == (2, 1, 1)
    assert stats["total_chunks"] == client.get(f"/api/documents/{ready}").json()["chunk_count"]
    kinds = [a["kind"] for a in stats["recent_activity"]]
    assert kinds == ["document_failed", "document_ready"]  # newest first
