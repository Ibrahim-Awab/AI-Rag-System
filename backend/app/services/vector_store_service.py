"""
Phase 6 — Vector database storage (ChromaDB).

ChromaDB stores, for every chunk, one *record*:

    id         "3f1c..._chunk_12"           unique and deterministic
    embedding  [0.0623, 0.0549, ...]        384 floats (we compute them, Chroma only stores them)
    document   "Annual Leave\\n\\nEmployees..."  the chunk text (Chroma calls it "document")
    metadata   {"document_id": ..., "filename": ..., "page_number": 4, ...}

and builds an HNSW index over the embeddings so nearest-neighbour search
(Phase 8) doesn't have to compare the query with every stored vector.

Data is persisted on disk in CHROMA_DIR (SQLite + binary index files) and
survives restarts. Deleting that folder resets the vector store.

All Chroma calls go through this module, and every Chroma exception is
translated into VectorStoreError, so the rest of the app never imports chromadb.
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.services.chunking_service import Chunk

logger = logging.getLogger(__name__)

# The distance function is fixed when a collection is created and cannot be
# changed afterwards. "cosine" makes Chroma return cosine DISTANCE = 1 - similarity.
DISTANCE_FUNCTION = "cosine"

# Chroma limits how many records one call may write (5,461 in chromadb 1.5);
# we stay well below it.
UPSERT_BATCH_SIZE = 500

_clients: dict[tuple[Path, bool], object] = {}
_client_lock = threading.Lock()


@dataclass
class StoredChunk:
    """A chunk as read back from ChromaDB (used by the chunk inspector)."""

    id: str
    text: str
    metadata: dict
    embedding: np.ndarray | None = None


def _get_client(chroma_dir: Path, persist: bool = True):
    """
    One client per (directory, mode) for the whole process.

    persist=True  -> PersistentClient: data on disk in `chroma_dir`, survives restarts.
    persist=False -> EphemeralClient: in memory only (tests, experiments).
    """
    key = (chroma_dir, persist)
    with _client_lock:
        if key not in _clients:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            chroma_settings = ChromaSettings(anonymized_telemetry=False)  # no usage data sent anywhere
            if persist:
                chroma_dir.mkdir(parents=True, exist_ok=True)
                _clients[key] = chromadb.PersistentClient(path=str(chroma_dir), settings=chroma_settings)
            else:
                _clients[key] = chromadb.EphemeralClient(settings=chroma_settings)
        return _clients[key]


def get_collection(settings: Settings):
    """
    Open (or create on first use) the persistent collection.

    The embedding model's name is stored in the collection's metadata. Vectors
    from different models live in different "spaces" and can't be compared
    (docs/technical-guide.md, Phase 7), so if the configured model changed since the collection
    was built, we refuse to use it instead of returning meaningless results.
    """
    try:
        collection = _get_client(settings.chroma_dir, settings.chroma_persist).get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={
                "hnsw:space": DISTANCE_FUNCTION,
                "embedding_model": settings.embedding_model_name,
            },
            embedding_function=None,  # we always pass our own embeddings (technical guide, decision D4)
        )
    except Exception as exc:
        logger.exception("vector_store_unavailable")
        raise VectorStoreError() from exc

    # Note: for an EXISTING collection, Chroma ignores the metadata passed above
    # and returns what was stored at creation time — exactly what we check here.
    stored_model = (collection.metadata or {}).get("embedding_model")
    if stored_model != settings.embedding_model_name:
        raise VectorStoreError(
            f"The vector store was built with '{stored_model}', but EMBEDDING_MODEL_NAME is "
            f"'{settings.embedding_model_name}'. Re-index all documents (delete {settings.chroma_dir}) "
            "or switch the model back."
        )
    return collection


def add_chunks(chunks: list[Chunk], embeddings: np.ndarray, settings: Settings) -> int:
    """
    Upsert chunks with their vectors. Upsert = insert new IDs, overwrite existing
    ones — because chunk IDs are deterministic, re-processing a document replaces
    its records instead of duplicating them.
    """
    if len(chunks) != len(embeddings):
        raise VectorStoreError(f"{len(chunks)} chunks but {len(embeddings)} embeddings.")
    collection = get_collection(settings)
    try:
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch = chunks[start : start + UPSERT_BATCH_SIZE]
            collection.upsert(
                ids=[chunk.id for chunk in batch],
                embeddings=embeddings[start : start + UPSERT_BATCH_SIZE],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk.metadata() for chunk in batch],
            )
    except Exception as exc:
        logger.exception("vector_store_upsert_failed", extra={"chunks": len(chunks)})
        raise VectorStoreError("Could not save the document's vectors.") from exc
    return len(chunks)


def delete_document_chunks(document_id: str, settings: Settings) -> None:
    """Remove every record whose metadata says it belongs to `document_id`."""
    collection = get_collection(settings)
    try:
        collection.delete(where={"document_id": document_id})
    except Exception as exc:
        logger.exception("vector_store_delete_failed", extra={"document_id": document_id})
        raise VectorStoreError("Could not delete the document's vectors.") from exc


def get_document_chunks(
    document_id: str,
    settings: Settings,
    *,
    include_embeddings: bool = False,
) -> list[StoredChunk]:
    """All stored chunks of one document, ordered by chunk_index."""
    collection = get_collection(settings)
    include = ["documents", "metadatas"] + (["embeddings"] if include_embeddings else [])
    try:
        result = collection.get(where={"document_id": document_id}, include=include)
    except Exception as exc:
        logger.exception("vector_store_get_failed", extra={"document_id": document_id})
        raise VectorStoreError() from exc

    chunks = [
        StoredChunk(
            id=result["ids"][i],
            text=result["documents"][i],
            metadata=result["metadatas"][i],
            embedding=np.asarray(result["embeddings"][i]) if include_embeddings else None,
        )
        for i in range(len(result["ids"]))
    ]
    # Chroma doesn't guarantee an order; the reading order is chunk_index.
    return sorted(chunks, key=lambda chunk: chunk.metadata.get("chunk_index", 0))


@dataclass
class QueryMatch:
    """One nearest-neighbour result from Chroma."""

    id: str
    text: str
    metadata: dict
    distance: float                   # cosine DISTANCE as computed by Chroma (0 = identical)
    embedding: np.ndarray | None = None


def query(
    query_vector: np.ndarray,
    settings: Settings,
    *,
    top_k: int,
    document_ids: list[str] | None = None,
    include_embeddings: bool = False,
) -> list[QueryMatch]:
    """
    Find the `top_k` stored chunks nearest to `query_vector` (Phase 8).

    THIS is where cosine similarity is calculated during a search: inside
    Chroma, which walks its HNSW index computing cosine distance
    (1 - cosine similarity) between the query vector and stored vectors.
    Results come back sorted by distance, closest first.

    `document_ids`: restrict the search to these documents (metadata filter).
    None = search everything.
    """
    if document_ids is not None and not document_ids:
        return []  # Chroma rejects an empty $in list; "no documents" means "no results"
    collection = get_collection(settings)
    include = ["documents", "metadatas", "distances"] + (["embeddings"] if include_embeddings else [])
    try:
        result = collection.query(
            query_embeddings=[np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results=top_k,  # if fewer records exist, Chroma simply returns fewer
            where={"document_id": {"$in": document_ids}} if document_ids else None,
            include=include,
        )
    except Exception as exc:
        logger.exception("vector_store_query_failed")
        raise VectorStoreError("Search is temporarily unavailable.") from exc

    # Chroma supports several query vectors per call; we send one, so take index [0].
    ids = result["ids"][0]
    return [
        QueryMatch(
            id=ids[i],
            text=result["documents"][0][i],
            metadata=result["metadatas"][0][i],
            distance=float(result["distances"][0][i]),
            embedding=np.asarray(result["embeddings"][0][i]) if include_embeddings else None,
        )
        for i in range(len(ids))
    ]


def count(settings: Settings) -> int:
    """Total number of stored chunks across all documents."""
    try:
        return get_collection(settings).count()
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError() from exc


def check_vector_store(settings: Settings) -> bool:
    """Health check: can we open the collection and count its records?"""
    try:
        count(settings)
        return True
    except VectorStoreError:
        return False
