"""
Domain exceptions.

Services raise these instead of FastAPI's `HTTPException`, so business logic
stays independent of HTTP. `main.py` registers one handler that converts any
`AppError` into the standard error response:

    {"error": {"code": "FILE_TOO_LARGE", "message": "...", "request_id": "..."}}

Each subclass fixes its machine-readable `code` (the frontend maps codes to
friendly messages) and its HTTP `status_code`.
"""

from typing import Any


class AppError(Exception):
    """Base class for all expected, user-facing errors."""

    code: str = "APP_ERROR"
    status_code: int = 400
    default_message: str = "The request could not be processed."

    def __init__(self, message: str | None = None, *, details: Any = None) -> None:
        self.message = message or self.default_message
        self.details = details  # optional extra info for the client (must be JSON-serialisable)
        super().__init__(self.message)


# --- Upload / documents (Phase 1) ---------------------------------------------

class UnsupportedFileError(AppError):
    code = "UNSUPPORTED_FILE"
    status_code = 415
    default_message = "Only PDF, DOCX, PPTX, XLSX and TXT files are supported."


class FileTooLargeError(AppError):
    code = "FILE_TOO_LARGE"
    status_code = 413
    default_message = "The file exceeds the maximum upload size."


class EmptyFileError(AppError):
    code = "EMPTY_FILE"
    status_code = 400
    default_message = "The uploaded file is empty."


class DuplicateDocumentError(AppError):
    code = "DUPLICATE_DOCUMENT"
    status_code = 409
    default_message = "This document has already been uploaded."


class DocumentBusyError(AppError):
    code = "DOCUMENT_BUSY"
    status_code = 409
    default_message = "This document is still being processed. Try again when it has finished."


class InvalidSettingsError(AppError):
    code = "INVALID_SETTINGS"
    status_code = 422
    default_message = "The settings are invalid."


class NotFoundError(AppError):
    code = "NOT_FOUND"
    status_code = 404
    default_message = "The requested resource was not found."


class DocumentNotFoundError(NotFoundError):
    default_message = "Document not found."


class ConversationNotFoundError(NotFoundError):
    default_message = "Conversation not found."


class MessageNotFoundError(NotFoundError):
    default_message = "Message not found."


# --- Chat (Phase 12) ------------------------------------------------------------

class NoDocumentsError(AppError):
    code = "NO_DOCUMENTS"
    status_code = 400
    default_message = "Upload and process at least one document before asking questions."


class NotRetryableError(AppError):
    code = "NOT_RETRYABLE"
    status_code = 409
    default_message = "Only the last, unanswered question of a conversation can be retried."


# --- Processing pipeline (Phases 2–8) -----------------------------------------

class ExtractionError(AppError):
    code = "EXTRACTION_FAILED"
    status_code = 422
    default_message = "Text could not be extracted from this document."


class EmbeddingError(AppError):
    code = "EMBEDDING_FAILED"
    status_code = 503
    default_message = "The embedding model is unavailable."


class VectorStoreError(AppError):
    code = "VECTOR_STORE_ERROR"
    status_code = 503
    default_message = "The vector database is temporarily unavailable."


# --- LLM (Phase 10) -----------------------------------------------------------

class LLMNotConfiguredError(AppError):
    code = "LLM_NOT_CONFIGURED"
    status_code = 503
    default_message = "The LLM is not configured. Set the API key (OPENAI_API_KEY or GEMINI_API_KEY) in backend/.env."


class LLMRateLimitError(AppError):
    code = "LLM_RATE_LIMITED"
    status_code = 429
    default_message = "The LLM rate limit was reached. Please try again shortly."


class LLMQuotaExceededError(AppError):
    """Out of credit / billing problem: unlike a rate limit, waiting won't help."""

    code = "LLM_QUOTA_EXCEEDED"
    status_code = 429
    default_message = "The OpenAI account has no remaining credits. Add credits in the OpenAI billing settings."


class LLMTimeoutError(AppError):
    code = "LLM_TIMEOUT"
    status_code = 504
    default_message = "The LLM took too long to respond. Please try again."


class LLMProviderError(AppError):
    code = "LLM_ERROR"
    status_code = 502
    default_message = "The LLM provider returned an error."


# --- Demo login -----------------------------------------------------------------

class InvalidPasswordError(AppError):
    code = "INVALID_PASSWORD"
    status_code = 401
    default_message = "Wrong password."


class UnauthorizedError(AppError):
    code = "UNAUTHORIZED"
    status_code = 401
    default_message = "Please log in."
