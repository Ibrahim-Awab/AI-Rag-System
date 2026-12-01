"""
Structured logging.

Every log record becomes one JSON object per line, e.g.

    {"ts": "2026-12-01T10:15:04.123Z", "level": "INFO", "logger": "app.main",
     "event": "request_completed", "request_id": "a91f2c3b4d5e",
     "method": "GET", "path": "/api/health", "status_code": 200, "duration_ms": 3.1}

Why JSON? Logs become machine-searchable ("show all failed documents",
"average LLM latency") instead of free text you have to grep.

Usage from any module — the message is a short event name, the details go in
`extra`:

    logger = logging.getLogger(__name__)
    logger.info("document_processed", extra={"document_id": doc_id, "chunks": 38})

`extra` keys must not clash with LogRecord's own attributes (filename, name,
module, msg, args, lineno, ...): Python raises KeyError for those — so a log
call inside an `except` block would itself crash. Use e.g. "document_filename".

The current request ID is attached to every record automatically, so all log
lines produced while handling one HTTP request can be correlated.
"""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

# A ContextVar is like a global variable that is isolated per request (per
# asyncio task / thread context). The request-ID middleware sets it; the log
# filter below reads it.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributes every LogRecord has. Anything else on a record came from `extra=`.
_STANDARD_RECORD_ATTRS = set(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime", "request_id", "color_message"}  # color_message: uvicorn's ANSI-coloured duplicate


class RequestIdFilter(logging.Filter):
    """Copy the current request ID onto every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def _extra_fields(record: logging.LogRecord) -> dict:
    return {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_")
    }


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        if getattr(record, "request_id", None):
            payload["request_id"] = record.request_id
        payload.update(_extra_fields(record))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # default=str: never crash on non-JSON values (Path, UUID, datetime...)
        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Human-readable alternative for local development (LOG_FORMAT=text)."""

    def format(self, record: logging.LogRecord) -> str:
        time = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        rid = f" [{record.request_id}]" if getattr(record, "request_id", None) else ""
        extras = " ".join(f"{k}={v}" for k, v in _extra_fields(record).items())
        line = f"{time} {record.levelname:<7} {record.name}{rid}: {record.getMessage()} {extras}".rstrip()
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    """Install our handler on the root logger. Safe to call more than once."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(RequestIdFilter())

    root = logging.getLogger()
    root.handlers.clear()  # avoid duplicate lines when called twice (tests, --reload)
    root.addHandler(handler)
    root.setLevel(level)

    # Route uvicorn's own loggers through our handler, so all output has one format.
    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    # Our middleware already logs every request with its request_id and duration,
    # so uvicorn's access log would just duplicate it.
    logging.getLogger("uvicorn.access").disabled = True

    # Third-party libraries can be very chatty at INFO level.
    for noisy in ("httpx", "httpcore", "chromadb", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
