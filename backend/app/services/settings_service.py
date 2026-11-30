"""
Runtime settings: the knobs the Settings page can change without a restart.

    effective value = user override (SQLite `settings` table) if present
                      else the default from .env (core/config.py)

Changing chunk_size / chunk_overlap affects documents processed AFTERWARDS;
already-indexed documents keep their chunks until they are re-processed.
"""

import logging
import sqlite3

from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import InvalidSettingsError
from app.db.repositories import SettingsRepository
from app.models.schemas import RetrievalSettings, RetrievalSettingsUpdate

logger = logging.getLogger(__name__)

RUNTIME_KEYS = list(RetrievalSettings.model_fields)


def default_retrieval_settings(settings: Settings) -> RetrievalSettings:
    return RetrievalSettings(**{key: getattr(settings, key) for key in RUNTIME_KEYS})


def get_retrieval_settings(connection: sqlite3.Connection, settings: Settings) -> RetrievalSettings:
    """Defaults from .env, overlaid with whatever the user changed."""
    values = default_retrieval_settings(settings).model_dump()
    overrides = {k: v for k, v in SettingsRepository(connection).get_all().items() if k in RUNTIME_KEYS}
    values.update(overrides)
    try:
        return RetrievalSettings(**values)
    except ValidationError:
        # Stored overrides became invalid (e.g. .env defaults changed underneath
        # them). Fall back to defaults rather than breaking every request.
        logger.warning("stored_settings_invalid_using_defaults", extra={"overrides": overrides})
        return default_retrieval_settings(settings)


def update_retrieval_settings(
    connection: sqlite3.Connection, settings: Settings, update: RetrievalSettingsUpdate
) -> RetrievalSettings:
    """
    Apply a partial update. The MERGED result is validated as a whole, so e.g.
    lowering chunk_size below the current chunk_overlap is rejected.
    """
    changes = update.model_dump(exclude_none=True)
    merged = get_retrieval_settings(connection, settings).model_dump() | changes
    try:
        validated = RetrievalSettings(**merged)
    except ValidationError as exc:
        raise InvalidSettingsError(
            "Invalid settings: " + "; ".join(_describe(e) for e in exc.errors()),
            details=[{"field": ".".join(map(str, e["loc"])) or None, "message": e["msg"]} for e in exc.errors()],
        ) from None
    SettingsRepository(connection).set_many(changes)
    logger.info("settings_updated", extra={"changes": changes})
    return validated


def reset_retrieval_settings(connection: sqlite3.Connection, settings: Settings) -> RetrievalSettings:
    SettingsRepository(connection).clear()
    logger.info("settings_reset")
    return default_retrieval_settings(settings)


def _describe(error: dict) -> str:
    field = ".".join(map(str, error["loc"]))
    return f"{field}: {error['msg']}" if field else error["msg"].removeprefix("Value error, ")
