"""
Pydantic request/response schemas.

These define the JSON contract between backend and frontend. FastAPI uses them
to validate input, serialise output, and generate the OpenAPI docs at /docs.
The frontend's `types/api.ts` mirrors these definitions.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


# --- Errors (Phase 13) -------------------------------------------------------

class ErrorDetail(BaseModel):
    code: str = Field(examples=["FILE_TOO_LARGE"])
    message: str = Field(examples=["The file exceeds the 25 MB limit."])
    request_id: str | None = None
    details: Any = None


class ErrorResponse(BaseModel):
    """Every error returned by the API has this shape."""

    error: ErrorDetail


# --- Health -------------------------------------------------------------------

ComponentStatus = Literal["ok", "error", "configured", "not_configured", "loaded", "not_loaded"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    # One entry per dependency.
    components: dict[str, ComponentStatus]


# --- Documents (Phase 1) ------------------------------------------------------

DocumentStatus = Literal["processing", "ready", "failed"]
FileType = Literal["pdf", "docx", "pptx", "xlsx", "txt"]


class DocumentResponse(BaseModel):
    """A document as the frontend sees it. Internal fields (stored path, hash) are not exposed."""

    # from_attributes: build directly from a DocumentRecord dataclass.
    model_config = {"from_attributes": True}

    id: str
    filename: str
    file_type: FileType
    size_bytes: int
    status: DocumentStatus
    chunk_count: int
    page_count: int | None
    error_message: str | None
    created_at: str
    updated_at: str


class ChunkResponse(BaseModel):
    """One chunk as stored in ChromaDB."""

    id: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    char_count: int
    text: str
    # Only with ?include_embedding=true: the vector's size and first values, for learning.
    embedding_dimensions: int | None = None
    embedding_preview: list[float] | None = None


class ChunkListResponse(BaseModel):
    document_id: str
    total: int
    offset: int
    limit: int
    chunks: list[ChunkResponse]
