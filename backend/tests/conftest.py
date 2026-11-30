"""
Shared pytest fixtures.

Tests never use the real backend/.env or real data folders: each test gets
Settings pointing at a fresh temporary directory, with no OpenAI key.
"""

import hashlib
import re
import uuid
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services import embedding_service


class FakeEmbeddingModel:
    """
    Stands in for SentenceTransformer in fast tests: no 90 MB download, no torch.

    Each word is hashed into one of 384 dimensions (a "bag of words"), then the
    vector is normalised. Texts sharing words get similar vectors, which is
    enough to test the pipeline's plumbing. Real semantic behaviour is tested
    with the real model in tests marked `slow`.
    """

    max_seq_length = 256
    dimensions = 384

    def get_embedding_dimension(self) -> int:
        return self.dimensions

    def tokenizer(self, texts, add_special_tokens=True):
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}  # words + [CLS] + [SEP]

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
            if not vectors[row].any():
                vectors[row, 0] = 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def fake_embedding_model(request, monkeypatch):
    """Use FakeEmbeddingModel everywhere, except in tests marked @pytest.mark.slow."""
    if request.node.get_closest_marker("slow"):
        yield None
        return
    fake = FakeEmbeddingModel()
    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda name, device="cpu": fake)
    yield fake


@pytest.fixture(scope="session")
def shared_chroma_dir(tmp_path_factory) -> Path:
    """
    One ChromaDB folder for the whole test session: opening a Chroma client
    costs a few seconds, so tests share the client and stay isolated by each
    using their own collection (see `settings`).
    """
    return tmp_path_factory.mktemp("chroma_db")


@pytest.fixture
def settings(tmp_path: Path, shared_chroma_dir: Path) -> Settings:
    return Settings(
        _env_file=None,  # ignore backend/.env
        app_env="test",
        log_level="WARNING",
        storage_dir=tmp_path / "storage",
        chroma_dir=shared_chroma_dir,
        chroma_collection_name=f"test_{uuid.uuid4().hex}",  # a fresh, empty collection per test
        sqlite_path=tmp_path / "data" / "app.db",
        openai_api_key="",  # explicit, in case the developer's shell exports one
        embedding_preload=False,  # never load the real model in fast tests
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
