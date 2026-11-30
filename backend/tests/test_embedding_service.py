"""
Phase 5 — embedding tests.

Fast tests use FakeEmbeddingModel (see conftest.py) to test our code's logic.
Tests marked `slow` load the real all-MiniLM-L6-v2:  pytest -m slow
"""

import logging

import numpy as np
import pytest

from app.core.exceptions import EmbeddingError
from app.services import embedding_service
from app.utils.vector_math import cosine_similarity

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_real_get_embedding_model = embedding_service.get_embedding_model  # captured before the autouse fake


# --- Our logic (fake model) -------------------------------------------------------------

def test_embed_texts_shape_dtype_and_normalisation():
    vectors = embedding_service.embed_texts(["first chunk", "second chunk", "third"], model_name=MODEL)
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)


def test_embed_query_returns_single_vector_matching_embed_texts():
    query = embedding_service.embed_query("how many days", model_name=MODEL)
    assert query.shape == (384,)
    assert np.allclose(query, embedding_service.embed_texts(["how many days"], model_name=MODEL)[0])


def test_empty_input_raises():
    with pytest.raises(EmbeddingError):
        embedding_service.embed_texts([], model_name=MODEL)


def test_wrong_output_shape_is_detected(fake_embedding_model, monkeypatch):
    monkeypatch.setattr(fake_embedding_model, "encode", lambda texts, **kw: np.ones((len(texts) - 1, 384)))
    with pytest.raises(EmbeddingError, match="Unexpected embedding shape"):
        embedding_service.embed_texts(["a", "b"], model_name=MODEL)


def test_model_errors_become_embedding_errors(fake_embedding_model, monkeypatch):
    def broken(texts, **kwargs):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(fake_embedding_model, "encode", broken)
    with pytest.raises(EmbeddingError, match="failed to process"):
        embedding_service.embed_texts(["a"], model_name=MODEL)


def test_truncation_is_logged(fake_embedding_model, monkeypatch, caplog):
    monkeypatch.setattr(fake_embedding_model, "max_seq_length", 5)
    with caplog.at_level(logging.WARNING):
        embedding_service.embed_texts(["one two three four five six seven", "short"], model_name=MODEL)
    record = next(r for r in caplog.records if r.getMessage() == "chunks_truncated_by_embedding_model")
    assert record.truncated == 1 and record.total == 2


# --- Real model -------------------------------------------------------------------------

@pytest.mark.slow
def test_real_model_properties():
    info = embedding_service.get_model_info(MODEL)
    assert info["dimensions"] == 384
    assert info["max_seq_length"] == 256
    vector = embedding_service.embed_query("Employees are entitled to 25 days of paid annual leave.", model_name=MODEL)
    assert vector.shape == (384,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.slow
def test_real_tokenizer_matches_readme():
    tokenizer = embedding_service.get_embedding_model(MODEL).tokenizer
    ids = tokenizer("Employees are entitled to 25 days")["input_ids"]
    assert ids == [101, 5126, 2024, 4709, 2000, 2423, 2420, 102]
    assert tokenizer.convert_ids_to_tokens(ids) == ["[CLS]", "employees", "are", "entitled", "to", "25", "days", "[SEP]"]


@pytest.mark.slow
def test_real_model_captures_meaning_not_just_words():
    question = "How many vacation days do I get?"
    leave = "Employees are entitled to 25 days of paid annual leave per calendar year."
    parking = "Parking permits are issued by the facilities team at reception."
    q, l, p = embedding_service.embed_texts([question, leave, parking], model_name=MODEL)
    # "vacation" never appears in the leave sentence, yet it is the closest match.
    assert cosine_similarity(q, l) > cosine_similarity(q, p) + 0.2
    # Normalised vectors: cosine similarity is exactly the dot product.
    assert cosine_similarity(q, l) == pytest.approx(float(np.dot(q, l)), abs=1e-5)


@pytest.mark.slow
def test_unknown_model_raises_embedding_error():
    with pytest.raises(EmbeddingError, match="Could not load"):
        _real_get_embedding_model("this-org-does-not-exist/no-such-model-xyz")
