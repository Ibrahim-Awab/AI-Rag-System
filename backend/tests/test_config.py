import pytest
from pydantic import ValidationError

from app.core.config import BACKEND_DIR, Settings


def make(**overrides) -> Settings:
    return Settings(**{"_env_file": None, "openai_api_key": "", **overrides})


def test_defaults_match_documentation():
    s = make()
    assert s.chunk_size == 800
    assert s.chunk_overlap == 150
    assert s.top_k == 5
    assert s.similarity_threshold == 0.30
    assert s.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"


def test_relative_paths_are_resolved_against_backend_dir():
    s = make(storage_dir="storage", sqlite_path="data/app.db")
    assert s.storage_dir == BACKEND_DIR / "storage"
    assert s.sqlite_path == BACKEND_DIR / "data" / "app.db"


def test_absolute_paths_are_kept(tmp_path):
    assert make(storage_dir=tmp_path).storage_dir == tmp_path


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        make(chunk_size=500, chunk_overlap=500)


@pytest.mark.parametrize("field,value", [("top_k", 0), ("top_k", 21), ("similarity_threshold", 1.5)])
def test_out_of_range_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        make(**{field: value})


def test_values_are_read_from_environment(monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("CHUNK_SIZE", "1000")
    s = Settings(_env_file=None)
    assert s.top_k == 7
    assert s.chunk_size == 1000


def test_cors_origins_are_split_on_commas():
    s = make(cors_origins="http://localhost:3000, http://127.0.0.1:3000,")
    assert s.cors_origin_list == ["http://localhost:3000", "http://127.0.0.1:3000"]


def test_api_key_is_hidden_and_detected():
    s = make(openai_api_key="sk-test-123")
    assert s.llm_configured
    assert "sk-test-123" not in repr(s)
    assert not make().llm_configured


@pytest.mark.parametrize("name", ["ab", "-documents", "my collection", "docs!"])
def test_invalid_chroma_collection_name_fails_at_startup(name):
    with pytest.raises(ValidationError):
        make(chroma_collection_name=name)
