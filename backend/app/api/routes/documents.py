"""
Document endpoints.

Handlers only translate HTTP <-> service calls; all logic is in
`services/document_service.py`.

The handlers are plain `def` (not `async def`): the work they do — copying
files, hashing, SQLite — is blocking, and FastAPI runs `def` handlers in a
thread pool so they don't block the event loop.
"""

from fastapi import APIRouter, BackgroundTasks, UploadFile, status

from app.api.dependencies import DbDep, SettingsDep
from app.models.schemas import DocumentResponse, ErrorResponse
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
    # Runs after the response has been sent (see D2 in the README).
    background_tasks.add_task(document_service.process_document, record.id, settings)
    return DocumentResponse.model_validate(record)


@router.get("", response_model=list[DocumentResponse])
def list_documents(db: DbDep) -> list[DocumentResponse]:
    return [DocumentResponse.model_validate(r) for r in document_service.list_documents(db)]


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_document(document_id: str, db: DbDep) -> DocumentResponse:
    return DocumentResponse.model_validate(document_service.get_document(db, document_id))


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
)
def delete_document(document_id: str, db: DbDep, settings: SettingsDep) -> None:
    document_service.delete_document(db, document_id, settings)
