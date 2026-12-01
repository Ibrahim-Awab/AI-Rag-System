"""
Document service: the document lifecycle.

    upload ──▶ create_document()  ──▶ status "processing" ──▶ process_document() (background)
                                                            ├─▶ "ready"   (Phases D–G fill this in)
                                                            └─▶ "failed"  (+ error_message)
    delete ──▶ delete_document()   removes vectors (Phase G), the stored file and the row

Route handlers stay thin: they pass HTTP inputs in and get records/exceptions out.
"""

import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    DocumentBusyError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    ExtractionError,
)
from app.db.database import get_connection
from app.db.repositories import DocumentRecord, DocumentRepository
from app.services import embedding_service, settings_service, suggestion_service, vector_store_service
from app.services.chunking_service import chunk_sections
from app.services.extraction_service import extract_text
from app.services.llm_service import get_llm_provider
from app.services.preprocessing_service import preprocess_sections
from app.utils.file_validation import (
    get_file_type,
    is_within_directory,
    sanitize_display_filename,
    save_stream_with_limit,
    validate_file_signature,
)

logger = logging.getLogger(__name__)

# An Office file may expand to at most this multiple of the upload limit (zip-bomb guard).
_MAX_EXPANSION_RATIO = 10


def stored_file_path(record: DocumentRecord, settings: Settings) -> Path:
    """`stored_path` holds only the file name; the folder comes from settings."""
    return settings.storage_dir / record.stored_path


# --- Upload (Phase 1) -------------------------------------------------------------

def create_document(
    source: BinaryIO,
    original_filename: str | None,
    connection: sqlite3.Connection,
    settings: Settings,
) -> DocumentRecord:
    """
    Validate and store an uploaded file, then create its database record.

    Steps (each can raise an AppError that becomes a 4xx response):
      1. extension check          -> 415
      2. copy with size limit     -> 413 / 400 empty   (also computes SHA-256)
      3. content signature check  -> 415
      4. duplicate check          -> 409
      5. move into place as storage/{document_id}{ext}, insert row (status "processing")
    """
    file_type = get_file_type(original_filename)  # 1
    display_name = sanitize_display_filename(original_filename or "")
    document_id = str(uuid.uuid4())
    extension = f".{file_type}"

    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name first; the final name only appears once the
    # file has passed every check, so storage/ never holds unvalidated files.
    temp_path = settings.storage_dir / f".upload-{document_id}.part"
    final_path = settings.storage_dir / f"{document_id}{extension}"
    if not is_within_directory(final_path, settings.storage_dir):  # defence in depth
        raise RuntimeError("Refusing to write outside the storage directory")

    saved = save_stream_with_limit(source, temp_path, settings.max_upload_size_bytes)  # 2
    try:
        validate_file_signature(  # 3
            temp_path,
            file_type,
            max_uncompressed_bytes=settings.max_upload_size_bytes * _MAX_EXPANSION_RATIO,
        )

        repo = DocumentRepository(connection)
        existing = repo.get_by_hash(saved.sha256)  # 4
        if existing:
            raise _duplicate_error(existing)

        temp_path.replace(final_path)  # 5 — atomic rename on the same filesystem
        try:
            record = repo.create(
                document_id=document_id,
                filename=display_name,
                stored_path=final_path.name,
                file_type=file_type,
                size_bytes=saved.size_bytes,
                content_hash=saved.sha256,
            )
        except sqlite3.IntegrityError:
            # Another identical upload won the race between our check and insert.
            final_path.unlink(missing_ok=True)
            existing = repo.get_by_hash(saved.sha256)
            raise _duplicate_error(existing) from None
        except BaseException:
            final_path.unlink(missing_ok=True)  # no row -> no file
            raise
    finally:
        temp_path.unlink(missing_ok=True)  # no-op if it was renamed

    logger.info(
        "upload_received",
        extra={
            "document_id": record.id,
            "file_type": file_type,
            "size_bytes": saved.size_bytes,
        },
    )
    return record


def _duplicate_error(existing: DocumentRecord | None) -> DuplicateDocumentError:
    if existing is None:
        return DuplicateDocumentError()
    return DuplicateDocumentError(
        f'This file was already uploaded as "{existing.filename}".',
        details={"document_id": existing.id, "status": existing.status},
    )


# --- Processing (Phases 2–6, background) ---------------------------------------------

def process_document(document_id: str, settings: Settings) -> None:
    """
    Run the ingestion pipeline for one document. Runs as a FastAPI background
    task after the upload response has been sent, so it opens its own database
    connection (the request's connection is already closed).

    It never raises: every outcome ends as status "ready" or "failed", because
    nobody is waiting on an HTTP response to report an exception to.
    """
    connection = get_connection(settings.sqlite_path)
    repo = DocumentRepository(connection)
    started = time.perf_counter()
    try:
        record = repo.get(document_id)
        if record is None:  # deleted before processing started
            return
        # Chunk size/overlap may have been changed on the Settings page.
        runtime = settings_service.get_retrieval_settings(connection, settings)
        result = _run_pipeline(
            record, settings, chunk_size=runtime.chunk_size, chunk_overlap=runtime.chunk_overlap
        )

        # The user may have deleted the document while we were working. Its
        # row and file are gone, so the vectors we just stored are orphans.
        if repo.get(document_id) is None:
            vector_store_service.delete_document_chunks(document_id, settings)
            logger.info("document_deleted_during_processing", extra={"document_id": document_id})
            return

        repo.mark_ready(
            document_id,
            chunk_count=result.chunk_count,
            page_count=result.page_count,
            chunk_size=runtime.chunk_size,
            chunk_overlap=runtime.chunk_overlap,
            suggested_questions=result.suggested_questions,
        )
        logger.info(
            "document_processed",
            extra={
                "document_id": document_id,
                "chunks": result.chunk_count,
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
    except AppError as exc:
        logger.warning(
            "document_failed",
            extra={"document_id": document_id, "code": exc.code, "error_message": exc.message},
        )
        _remove_partial_vectors(document_id, settings)
        repo.mark_failed(document_id, exc.message)
    except Exception:
        logger.exception("document_failed_unexpectedly", extra={"document_id": document_id})
        _remove_partial_vectors(document_id, settings)
        repo.mark_failed(document_id, "An unexpected error occurred while processing this document.")
    finally:
        connection.close()


def _remove_partial_vectors(document_id: str, settings: Settings) -> None:
    """A failed document must not leave half of its chunks searchable."""
    try:
        vector_store_service.delete_document_chunks(document_id, settings)
    except Exception:
        logger.exception("partial_vector_cleanup_failed", extra={"document_id": document_id})


@dataclass
class PipelineResult:
    chunk_count: int
    page_count: int | None
    suggested_questions: list[str]


def _run_pipeline(
    record: DocumentRecord, settings: Settings, *, chunk_size: int, chunk_overlap: int
) -> PipelineResult:
    """
    The ingestion pipeline, Phases 2–6:

        file ─▶ extract ─▶ clean ─▶ chunk ─▶ embed ─▶ store in ChromaDB ─▶ suggest questions

    Raises an AppError at the first step that fails.
    """
    path = stored_file_path(record, settings)
    if not path.is_file():
        raise AppError("The stored file is missing. Please upload the document again.")

    # Phase 2 — extraction: file -> raw text per page/slide/sheet/section
    started = time.perf_counter()
    extraction = extract_text(path, record.file_type, max_excel_rows=settings.max_excel_rows)
    extract_ms = round((time.perf_counter() - started) * 1000, 1)

    # Phase 3 — cleaning: normalise text, drop empty sections
    sections = preprocess_sections(extraction.sections, record.file_type)
    if not sections:
        raise ExtractionError("No meaningful text remained after cleaning.")

    logger.info(
        "text_extracted",
        extra={
            "document_id": record.id,
            "file_type": record.file_type,
            "page_count": extraction.page_count,
            "sections": len(sections),
            "empty_sections_skipped": len(extraction.sections) - len(sections),
            "characters": sum(len(s.text) for s in sections),
            "extract_ms": extract_ms,
        },
    )

    # Phase 4 — chunking: sections -> overlapping chunks with metadata.
    chunks = chunk_sections(
        sections,
        document_id=record.id,
        filename=record.filename,
        file_type=record.file_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ExtractionError("No chunks could be produced from this document.")
    lengths = [len(chunk.text) for chunk in chunks]
    logger.info(
        "chunks_created",
        extra={
            "document_id": record.id,
            "chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "min_chars": min(lengths),
            "avg_chars": round(sum(lengths) / len(lengths)),
            "max_chars": max(lengths),
        },
    )

    # Phase 5 — embeddings: one 384-dim vector per chunk, same order as `chunks`.
    started = time.perf_counter()
    embeddings = embedding_service.embed_texts(
        [chunk.text for chunk in chunks],
        model_name=settings.embedding_model_name,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    logger.info(
        "embeddings_created",
        extra={
            "document_id": record.id,
            "vectors": embeddings.shape[0],
            "dimensions": embeddings.shape[1],
            "embed_ms": round((time.perf_counter() - started) * 1000, 1),
        },
    )

    # Phase 6 — storage. Remove the document's old records first: when it is
    # re-processed with a different chunk size there may be FEWER chunks now,
    # and upsert alone would leave the old extra chunks behind.
    started = time.perf_counter()
    vector_store_service.delete_document_chunks(record.id, settings)
    stored = vector_store_service.add_chunks(chunks, embeddings, settings)
    logger.info(
        "vectors_stored",
        extra={
            "document_id": record.id,
            "records": stored,
            "store_ms": round((time.perf_counter() - started) * 1000, 1),
        },
    )
    # Example questions for the chat's empty state (best effort, never fails the document).
    provider = get_llm_provider(settings) if settings.llm_suggest_questions else None
    suggestions = suggestion_service.suggest_questions(sections, chunks, record.filename, provider)

    return PipelineResult(
        chunk_count=stored, page_count=extraction.page_count, suggested_questions=suggestions
    )


# --- Queries ----------------------------------------------------------------------

def list_documents(connection: sqlite3.Connection) -> list[DocumentRecord]:
    return DocumentRepository(connection).list_all()


def get_document(connection: sqlite3.Connection, document_id: str) -> DocumentRecord:
    record = DocumentRepository(connection).get(document_id)
    if record is None:
        raise DocumentNotFoundError()
    return record


def list_document_chunks(
    connection: sqlite3.Connection,
    document_id: str,
    settings: Settings,
    *,
    include_embeddings: bool = False,
) -> list[vector_store_service.StoredChunk]:
    """The chunks of one document exactly as stored in ChromaDB (chunk inspector)."""
    get_document(connection, document_id)  # 404 if the document doesn't exist
    return vector_store_service.get_document_chunks(
        document_id, settings, include_embeddings=include_embeddings
    )


def dashboard_stats(connection: sqlite3.Connection, activity_limit: int = 8) -> dict:
    """Counts and a merged, newest-first activity feed for the dashboard (SQLite only — fast)."""
    from app.db.repositories import ConversationRepository  # local import: avoids a cycle in type hints

    documents = DocumentRepository(connection).list_all()
    conversations = ConversationRepository(connection).list_all()
    by_status = {status: sum(1 for d in documents if d.status == status) for status in ("ready", "processing", "failed")}

    activity = []
    for d in documents:
        if d.status == "ready":
            detail = f"{d.chunk_count} chunk{'' if d.chunk_count == 1 else 's'} indexed"
        elif d.status == "failed":
            detail = d.error_message
        else:
            detail = "Processing…"
        activity.append({"kind": f"document_{d.status}", "title": d.filename, "detail": detail,
                         "timestamp": d.updated_at, "document_id": d.id})
    for c in conversations:
        activity.append({"kind": "conversation", "title": c.title, "detail": f"{c.message_count} message{'' if c.message_count == 1 else 's'}",
                         "timestamp": c.updated_at, "conversation_id": c.id})
    activity.sort(key=lambda item: item["timestamp"], reverse=True)

    return {
        "total_documents": len(documents),
        "ready_documents": by_status["ready"],
        "processing_documents": by_status["processing"],
        "failed_documents": by_status["failed"],
        "total_chunks": sum(d.chunk_count for d in documents if d.status == "ready"),
        "total_conversations": len(conversations),
        "recent_activity": activity[:activity_limit],
    }


# --- Re-processing --------------------------------------------------------------------

def start_reprocessing(connection: sqlite3.Connection, document_id: str) -> DocumentRecord:
    """
    Put a document back into "processing" so the pipeline can run again with
    the current settings — to retry a failed document, or to re-chunk a ready
    one after changing chunk size/overlap. The caller schedules process_document().
    """
    record = get_document(connection, document_id)
    if not DocumentRepository(connection).mark_processing(document_id):
        raise DocumentBusyError()  # two pipelines on one document would race each other
    logger.info("document_reprocessing", extra={"document_id": document_id, "previous_status": record.status})
    return get_document(connection, document_id)


# --- Deletion -------------------------------------------------------------------------

def delete_document(connection: sqlite3.Connection, document_id: str, settings: Settings) -> None:
    """
    Delete in dependency order so a failure never leaves orphans behind:
      1. vectors in ChromaDB — if this fails we stop; the row still exists, so the user can retry
      2. the stored file
      3. the database row
    """
    record = get_document(connection, document_id)
    vector_store_service.delete_document_chunks(document_id, settings)  # 1 — raises VectorStoreError on failure
    stored_file_path(record, settings).unlink(missing_ok=True)  # 2
    DocumentRepository(connection).delete(document_id)  # 3
    logger.info("document_deleted", extra={"document_id": document_id})


# --- Startup recovery -------------------------------------------------------------------

def recover_interrupted_documents(settings: Settings) -> int:
    """Mark documents left in 'processing' by a previous server run as failed (see D2)."""
    connection = get_connection(settings.sqlite_path)
    try:
        count = DocumentRepository(connection).fail_interrupted(
            "Processing was interrupted by a server restart. Please re-process or re-upload."
        )
    finally:
        connection.close()
    if count:
        logger.warning("interrupted_documents_recovered", extra={"count": count})
    return count
