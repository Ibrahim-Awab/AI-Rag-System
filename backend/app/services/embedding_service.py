"""
Phase 5 (and 7) — Embedding generation.

Turns text into vectors with Sentence Transformers' all-MiniLM-L6-v2:

    "Employees are entitled to 25 days"
      │ 1. tokenise       WordPiece → [CLS] employees are entitled to 25 days [SEP]
      │                   → ids [101, 5126, 2024, 4709, 2000, 2423, 2420, 102]
      │ 2. transformer    6 BERT layers with self-attention → one 384-dim vector PER TOKEN
      │ 3. mean pooling   average the token vectors → one 384-dim vector for the text
      │ 4. normalise      divide by its length → ‖v‖ = 1
      ▼
    [0.0478, 0.0585, 0.0636, -0.0085, ...]   (384 float32 numbers)

The SAME model must embed both the chunks (Phase 5) and the user's questions
(Phase 7): every model defines its own vector space, and vectors from two
different models cannot be compared.

See it for yourself:  python scripts/embedding_demo.py
"""

import logging
import threading
import time

import numpy as np

from app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

# One loaded model per (name, device), shared by the whole process. Loading
# takes seconds and ~100 MB of RAM, so it must never happen per request.
_models: dict[tuple[str, str], object] = {}
_load_lock = threading.Lock()  # two simultaneous first requests must not load it twice


def get_embedding_model(model_name: str, device: str = "cpu"):
    """Load the SentenceTransformer once (downloads ~90 MB on first ever use), then reuse it."""
    key = (model_name, device)
    if key in _models:
        return _models[key]
    with _load_lock:
        if key not in _models:  # re-check: another thread may have loaded it while we waited
            started = time.perf_counter()
            try:
                # Imported here, not at module top: importing torch takes several
                # seconds, and code paths that never embed shouldn't pay for it.
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(model_name, device=device)
            except Exception as exc:
                logger.exception("embedding_model_load_failed", extra={"model": model_name})
                raise EmbeddingError(
                    f"Could not load the embedding model '{model_name}'. "
                    "The first run needs internet access to download it."
                ) from exc
            _models[key] = model
            logger.info(
                "embedding_model_loaded",
                extra={
                    "model": model_name,
                    "device": device,
                    "dimensions": model.get_embedding_dimension(),
                    "max_seq_length": model.max_seq_length,
                    "load_ms": round((time.perf_counter() - started) * 1000),
                },
            )
    return _models[key]


def is_model_loaded(model_name: str, device: str = "cpu") -> bool:
    return (model_name, device) in _models


def get_model_info(model_name: str, device: str = "cpu") -> dict:
    """Dimensions and input limit of the model (loads it if needed)."""
    model = get_embedding_model(model_name, device)
    return {
        "model_name": model_name,
        "dimensions": model.get_embedding_dimension(),
        "max_seq_length": model.max_seq_length,  # tokens; longer input is truncated
        "device": device,
    }


def count_tokens(texts: list[str], model_name: str, device: str = "cpu") -> list[int]:
    """Number of WordPiece tokens per text, including [CLS] and [SEP]."""
    tokenizer = get_embedding_model(model_name, device).tokenizer
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=True)["input_ids"]]


def embed_texts(
    texts: list[str],
    *,
    model_name: str,
    device: str = "cpu",
    batch_size: int = 32,
) -> np.ndarray:
    """
    Embed many texts (document chunks). Returns an array of shape
    (len(texts), dimensions), float32, every row L2-normalised.
    """
    if not texts:
        raise EmbeddingError("Nothing to embed.")
    model = get_embedding_model(model_name, device)

    # The model silently truncates input beyond max_seq_length tokens; the cut-off
    # text would never be searchable. With ~800-character chunks this should not
    # happen, so warn if it does (it suggests CHUNK_SIZE is too large).
    token_counts = count_tokens(texts, model_name, device)
    truncated = sum(1 for n in token_counts if n > model.max_seq_length)
    if truncated:
        logger.warning(
            "chunks_truncated_by_embedding_model",
            extra={"truncated": truncated, "total": len(texts), "max_seq_length": model.max_seq_length,
                   "longest_tokens": max(token_counts)},
        )

    try:
        vectors = model.encode(
            texts,
            batch_size=batch_size,          # process this many texts per forward pass
            normalize_embeddings=True,      # ‖v‖ = 1, so cosine similarity = dot product
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        logger.exception("embedding_failed", extra={"texts": len(texts)})
        raise EmbeddingError("The embedding model failed to process the text.") from exc

    vectors = np.asarray(vectors, dtype=np.float32)
    # Guard against silent misalignment: vector i MUST belong to text i.
    if vectors.shape != (len(texts), model.get_embedding_dimension()):
        raise EmbeddingError(f"Unexpected embedding shape {vectors.shape} for {len(texts)} texts.")
    return vectors


def embed_query(text: str, *, model_name: str, device: str = "cpu") -> np.ndarray:
    """Embed one question (Phase 7) with the same model as the chunks. Returns shape (dimensions,)."""
    return embed_texts([text], model_name=model_name, device=device)[0]
