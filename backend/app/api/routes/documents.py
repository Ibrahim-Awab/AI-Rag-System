"""
Document endpoints.

Handlers only translate HTTP <-> service calls; all logic is in
`services/document_service.py`.

The handlers are plain `def` (not `async def`): the work they do — copying
files, hashing, SQLite — is blocking, and FastAPI runs `def` handlers in a
thread pool so they don't block the event loop.
"""

from fastapi import APIRouter, BackgroundTasks, Query, UploadFile, status

from app.api.dependencies import DbDep, SettingsDep
from app.models.schemas import ChunkListResponse, ChunkResponse, DashboardStats, DocumentResponse, ErrorResponse
from app.services import document_service

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"model": ErrorResponse, "description": "Empty file"},
        409: {"model": ErrorResponse, "description": "Duplicate document"},
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Unsupported or mismatched file type"},
    },
)
def upload_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    db: DbDep,
    settings: SettingsDep,
) -> DocumentResponse:
    """Upload one file. Returns immediately with status "processing"; poll GET /documents/{id}."""
    record = document_service.create_document(file.file, file.filename, db, settings)
    # Runs after the response has been sent (see decision D2 in docs/technical-guide.md).
    background_tasks.add_task(document_service.process_document, record.id, settings)
    return DocumentResponse.model_validate(record)


@router.get("", response_model=list[DocumentResponse])
def list_documents(db: DbDep) -> list[DocumentResponse]:
    return [DocumentResponse.model_validate(r) for r in document_service.list_documents(db)]


@router.get("/stats", response_model=DashboardStats)
def get_stats(db: DbDep) -> DashboardStats:
    """Dashboard numbers and recent activity. Declared before /{document_id} so "stats" isn't read as an ID."""
    return DashboardStats(**document_service.dashboard_stats(db))


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_document(document_id: str, db: DbDep) -> DocumentResponse:
    return DocumentResponse.model_validate(document_service.get_document(db, document_id))


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkListResponse,
    responses={404: {"model": ErrorResponse}},
)
def list_document_chunks(
    document_id: str,
    db: DbDep,
    settings: SettingsDep,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    include_embedding: bool = Query(default=False, description="Add each vector's size and first 8 values"),
) -> ChunkListResponse:
    """Inspect a document's chunks exactly as stored in the vector database."""
    stored = document_service.list_document_chunks(
        db, document_id, settings, include_embeddings=include_embedding
    )
    page = stored[offset : offset + limit]
    chunks = [
        ChunkResponse(
            id=chunk.id,
            chunk_index=chunk.metadata["chunk_index"],
            page_number=chunk.metadata.get("page_number"),
            section_title=chunk.metadata.get("section_title"),
            char_count=chunk.metadata.get("char_count", len(chunk.text)),
            text=chunk.text,
            embedding_dimensions=len(chunk.embedding) if chunk.embedding is not None else None,
            embedding_preview=(
                [round(float(x), 4) for x in chunk.embedding[:8]] if chunk.embedding is not None else None
            ),
        )
        for chunk in page
    ]
    return ChunkListResponse(
        document_id=document_id, total=len(stored), offset=offset, limit=limit, chunks=chunks
    )


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def reprocess_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    db: DbDep,
    settings: SettingsDep,
) -> DocumentResponse:
    """Run the pipeline again with the current settings (retry a failed document, or re-chunk)."""
    record = document_service.start_reprocessing(db, document_id)
    background_tasks.add_task(document_service.process_document, record.id, settings)
    return DocumentResponse.model_validate(record)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
)
def delete_document(document_id: str, db: DbDep, settings: SettingsDep) -> None:
    document_service.delete_document(db, document_id, settings)
