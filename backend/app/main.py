"""
FastAPI application entry point.

Run from the backend/ directory:

    uvicorn app.main:app --reload

`create_app()` builds the application: logging, startup tasks, middleware,
exception handlers and routers. Tests call it with their own `Settings`
(temporary directories, no API key) so they never touch real data.
"""

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.routes import health
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging, request_id_var
from app.db.database import init_db

logger = logging.getLogger(__name__)

# Client-supplied request IDs are only accepted if they look harmless
# (they end up in logs and response headers).
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def error_response(status_code: int, code: str, message: str, details=None) -> JSONResponse:
    """Build the standard error envelope used by every error in the API."""
    body = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id_var.get(),
            "details": details,
        }
    }
    return JSONResponse(status_code=status_code, content=jsonable_encoder(body))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # --- Startup: runs once before the first request is served ---
        for directory in (settings.storage_dir, settings.chroma_dir):
            directory.mkdir(parents=True, exist_ok=True)
        init_db(settings.sqlite_path)
        logger.info(
            "app_started",
            extra={
                "version": __version__,
                "environment": settings.app_env,
                "llm_configured": settings.llm_configured,
            },
        )
        yield
        # --- Shutdown ---
        logger.info("app_stopped")

    app = FastAPI(
        title="Intelligent Document Q&A — RAG API",
        version=__version__,
        description="Upload documents and ask questions answered from their content.",
        lifespan=lifespan,
    )
    # Route dependencies read settings from here (see api/dependencies.py).
    app.state.settings = settings

    # --- Middleware -----------------------------------------------------------
    # Starlette runs middleware in reverse order of registration, so CORS
    # (added last) is the outermost layer and also adds its headers to errors.

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        """
        For every request:
        1. Assign a request ID (reuse the client's X-Request-ID if valid).
        2. Make it available to all log lines via a ContextVar.
        3. Log method, path, status and duration once the response is ready.
        4. Turn any unexpected exception into a generic 500 error response,
           keeping the stack trace in the logs only.
        """
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("unhandled_error", extra={"path": request.url.path})
                response = error_response(500, "INTERNAL_ERROR", "An unexpected error occurred.")
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request_completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    # --- Exception handlers ---------------------------------------------------

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        # Expected errors (bad input, not found...) are warnings, not crashes.
        logger.warning(
            "app_error",
            extra={"code": exc.code, "status_code": exc.status_code, "error_message": exc.message},
        )
        return error_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Pydantic's error list says exactly which field failed and why.
        return error_response(422, "VALIDATION_ERROR", "Invalid request data.", exc.errors())

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Framework errors such as 404 (unknown route) and 405 (wrong method).
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return error_response(exc.status_code, code, str(exc.detail))

    # --- Routers --------------------------------------------------------------
    app.include_router(health.router, prefix="/api")

    return app


# The ASGI app uvicorn serves (`uvicorn app.main:app`).
app = create_app()
