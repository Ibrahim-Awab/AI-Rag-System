"""Phase 6 — ChromaDB storage tests (real ChromaDB in a temporary directory)."""

import numpy as np
import pytest

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.services import vector_store_service
from app.services.chunking_service import Chunk


def make_chunks(document_id: str, n: int, page: int | None = 1) -> list[Chunk]:
    return [
        Chunk(id=f"{document_id}_chunk_{i}", text=f"{document_id} text {i}", document_id=document_id,
              filename=f"{document_id}.pdf", file_type="pdf", chunk_index=i, page_number=page, section_title=None)
        for i in range(n)
    ]


def unit_vectors(n: int, dims: int = 8, seed: int = 0) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(n, dims)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_persistent_mode_writes_to_disk(settings, tmp_path):
    settings = settings.model_copy(update={"chroma_persist": True, "chroma_dir": tmp_path / "chroma"})
    vector_store_service.add_chunks(make_chunks("doc1", 2), unit_vectors(2), settings)
    assert any((tmp_path / "chroma").iterdir())  # SQLite + index files on disk


def test_collection_uses_cosine_and_records_the_model(settings):
    collection = vector_store_service.get_collection(settings)
    assert collection.metadata["hnsw:space"] == "cosine"
    assert collection.metadata["embedding_model"] == settings.embedding_model_name


def test_add_and_read_back_in_chunk_order(settings):
    chunks = make_chunks("doc1", 12)
    vectors = unit_vectors(12)
    assert vector_store_service.add_chunks(chunks, vectors, settings) == 12

    stored = vector_store_service.get_document_chunks("doc1", settings, include_embeddings=True)
    assert [c.metadata["chunk_index"] for c in stored] == list(range(12))  # sorted, though Chroma has no order
    assert stored[3].text == "doc1 text 3"
    assert stored[3].metadata == chunks[3].metadata()
    assert np.allclose(stored[3].embedding, vectors[3], atol=1e-6)


def test_upsert_overwrites_instead_of_duplicating(settings):
    vector_store_service.add_chunks(make_chunks("doc1", 3), unit_vectors(3), settings)
    vector_store_service.add_chunks(make_chunks("doc1", 3), unit_vectors(3, seed=1), settings)
    assert vector_store_service.count(settings) == 3


def test_delete_only_removes_one_document(settings):
    vector_store_service.add_chunks(make_chunks("doc1", 4), unit_vectors(4), settings)
    vector_store_service.add_chunks(make_chunks("doc2", 2), unit_vectors(2, seed=1), settings)
    vector_store_service.delete_document_chunks("doc1", settings)
    assert vector_store_service.count(settings) == 2
    assert vector_store_service.get_document_chunks("doc1", settings) == []
    assert len(vector_store_service.get_document_chunks("doc2", settings)) == 2


def test_writes_happen_in_batches(settings, monkeypatch):
    monkeypatch.setattr(vector_store_service, "UPSERT_BATCH_SIZE", 10)
    vector_store_service.add_chunks(make_chunks("doc1", 25), unit_vectors(25), settings)
    assert vector_store_service.count(settings) == 25


def test_missing_metadata_values_are_simply_absent(settings):
    vector_store_service.add_chunks(make_chunks("doc1", 1, page=None), unit_vectors(1), settings)
    stored = vector_store_service.get_document_chunks("doc1", settings)[0]
    assert "page_number" not in stored.metadata


def test_chunk_embedding_count_mismatch(settings):
    with pytest.raises(VectorStoreError):
        vector_store_service.add_chunks(make_chunks("doc1", 3), unit_vectors(2), settings)


def test_data_survives_reopening(settings, tmp_path, monkeypatch):
    settings = settings.model_copy(update={"chroma_persist": True, "chroma_dir": tmp_path / "chroma"})
    vector_store_service.add_chunks(make_chunks("doc1", 5), unit_vectors(5), settings)
    monkeypatch.setattr(vector_store_service, "_clients", {})  # forget our client, as after a restart
    assert vector_store_service.count(settings) == 5


def test_changed_embedding_model_is_refused(settings, tmp_path):
    vector_store_service.add_chunks(make_chunks("doc1", 1), unit_vectors(1), settings)
    other = settings.model_copy(update={"embedding_model_name": "some-other/model"})
    with pytest.raises(VectorStoreError, match="was built with"):
        vector_store_service.get_collection(other)


def test_chroma_distance_is_one_minus_cosine(settings):
    """Where cosine similarity is calculated: inside Chroma, as a distance."""
    vectors = unit_vectors(3)
    vector_store_service.add_chunks(make_chunks("doc1", 3), vectors, settings)
    result = vector_store_service.get_collection(settings).query(
        query_embeddings=[vectors[0].tolist()], n_results=3, include=["distances"]
    )
    for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
        index = int(chunk_id.rsplit("_", 1)[1])
        assert distance == pytest.approx(1 - float(vectors[0] @ vectors[index]), abs=1e-5)


def test_health_check_fails_for_unusable_directory(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("a file where the chroma folder should be")
    settings = Settings(_env_file=None, openai_api_key="", chroma_dir=blocker, embedding_preload=False)
    assert vector_store_service.check_vector_store(settings) is False
