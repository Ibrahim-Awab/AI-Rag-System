"""
Shared FastAPI dependencies.

A dependency is a function FastAPI calls for us before a route handler runs;
its return value is injected as a parameter. This keeps route handlers short
and makes testing easy (tests can create the app with different settings).
"""

import sqlite3
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.db.database import get_connection
from app.services.llm_service import LLMProvider, get_llm_provider


def get_app_settings(request: Request) -> Settings:
    """The Settings object the app was created with (see `create_app`)."""
    return request.app.state.settings


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_db(settings: SettingsDep) -> Iterator[sqlite3.Connection]:
    """
    One SQLite connection per request, always closed afterwards.

    The `yield` makes this a generator dependency: code before `yield` runs
    before the handler, code after it (the `finally`) runs once the response
    has been sent — even if the handler raised an exception.
    """
    connection = get_connection(settings.sqlite_path)
    try:
        yield connection
    finally:
        connection.close()


DbDep = Annotated[sqlite3.Connection, Depends(get_db)]


def get_llm(settings: SettingsDep) -> LLMProvider:
    """
    The LLM provider for this request. Tests replace it with a fake via
    `app.dependency_overrides[get_llm] = ...` — no network, no API key.
    """
    return get_llm_provider(settings)


LLMDep = Annotated[LLMProvider, Depends(get_llm)]
