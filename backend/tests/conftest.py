"""
Shared pytest fixtures.

Tests never use the real backend/.env or real data folders: each test gets
Settings pointing at a fresh temporary directory, with no OpenAI key.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # ignore backend/.env
        app_env="test",
        log_level="WARNING",
        storage_dir=tmp_path / "storage",
        chroma_dir=tmp_path / "chroma_db",
        sqlite_path=tmp_path / "data" / "app.db",
        openai_api_key="",  # explicit, in case the developer's shell exports one
    )


@pytest.fixture
def app(settings: Settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    # Using TestClient as a context manager runs the lifespan (startup/shutdown),
    # which creates the folders and the database.
    with TestClient(app) as test_client:
        yield test_client
