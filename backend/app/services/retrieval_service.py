"""
Phases 7–8 — Query embedding, similarity search and retrieval.

    question ──▶ embed_query() ──▶ Chroma nearest-neighbour search (cosine distance)
             ──▶ similarity = 1 - distance ──▶ keep if similarity >= threshold

Top-K always returns K results, even when none of them are relevant (asking
about "Mars rovers" against an HR handbook still returns the K least-bad
chunks). The similarity threshold removes those. We keep the rejected
candidates too, flagged `above_threshold=False`, so the UI and the search
debug endpoint can show *why* something was excluded.

Measured with all-MiniLM-L6-v2 (Phase F demo): a question vs. a passage that
answers it ≈ 0.50–0.55, related topic ≈ 0.33, unrelated < 0.10.
"""

import logging
import sqlite3
import time
from dataclasses import dataclass, field

import numpy as np

from app.core.config import Settings
from app.db.repositories import DocumentRepository
from app.services import embedding_service, vector_store_service
from app.utils.vector_math import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    similarity: float        # 1 - distance; higher = more similar (what users see)
    distance: float          # raw cosine distance from Chroma; lower = more similar
    above_threshold: bool
    document_id: str
    filename: str
    chunk_index: int
    file_type: str | None = None
    page_number: int | None = None
    section_title: str | None = None
    # Only filled when verification is requested (search debug endpoint):
    numpy_similarity: float | None = None


@dataclass
class RetrievalResult:
    query: str
    top_k: int
    similarity_threshold: float
    candidates: list[RetrievedChunk]          # everything Chroma returned, best first
    searched_document_ids: list[str] | None   # None = all documents
    query_embedding: np.ndarray | None = field(default=None, repr=False)
    embed_ms: float = 0.0
    search_ms: float = 0.0

    @property
    def chunks(self) -> list[RetrievedChunk]:
        """Only the candidates that passed the similarity threshold."""
        return [c for c in self.candidates if c.above_threshold]


def distance_to_similarity(distance: float) -> float:
    """Chroma's cosine distance -> cosine similarity. The ONE place this conversion happens."""
    return 1.0 - distance


def resolve_document_filter(connection: sqlite3.Connection, document_ids: list[str] | None) -> list[str] | None:
    """
    Turn the user's document selection into the IDs to search.

    None / empty selection = search all documents. Otherwise only selected
    documents that exist and are `ready` are searched; a document that is
    processing or failed has no complete set of vectors to search.
    """
    if not document_ids:
        return None
    repo = DocumentRepository(connection)
    ready = []
    for document_id in dict.fromkeys(document_ids):  # de-duplicate, keep order
        record = repo.get(document_id)
        if record is not None and record.status == "ready":
            ready.append(document_id)
    return ready


def retrieve(
    query: str,
    settings: Settings,
    *,
    top_k: int,
    similarity_threshold: float,
    document_ids: list[str] | None = None,
    verify_with_numpy: bool = False,
) -> RetrievalResult:
    """
    Find the chunks most similar to `query`.

    `document_ids` must already be resolved (see resolve_document_filter):
    None = all documents, [] = nothing searchable.
    `verify_with_numpy=True` also recomputes every similarity by hand from the
    stored vectors, to show that Chroma's numbers are plain cosine similarity.
    """
    # Phase 7 — embed the question with the SAME model used for the chunks.
    started = time.perf_counter()
    query_vector = embedding_service.embed_query(
        query, model_name=settings.embedding_model_name, device=settings.embedding_device
    )
    embed_ms = round((time.perf_counter() - started) * 1000, 1)

    # Phase 8 — nearest-neighbour search inside Chroma.
    started = time.perf_counter()
    matches = vector_store_service.query(
        query_vector, settings, top_k=top_k, document_ids=document_ids, include_embeddings=verify_with_numpy
    )
    search_ms = round((time.perf_counter() - started) * 1000, 1)

    candidates = []
    for match in matches:
        similarity = distance_to_similarity(match.distance)
        candidates.append(
            RetrievedChunk(
                chunk_id=match.id,
                text=match.text,
                similarity=similarity,
                distance=match.distance,
                above_threshold=similarity >= similarity_threshold,
                document_id=match.metadata["document_id"],
                filename=match.metadata["filename"],
                chunk_index=match.metadata["chunk_index"],
                file_type=match.metadata.get("file_type"),
                page_number=match.metadata.get("page_number"),
                section_title=match.metadata.get("section_title"),
                numpy_similarity=(
                    cosine_similarity(query_vector, match.embedding) if verify_with_numpy else None
                ),
            )
        )

    result = RetrievalResult(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        candidates=candidates,
        searched_document_ids=document_ids,
        query_embedding=query_vector,
        embed_ms=embed_ms,
        search_ms=search_ms,
    )
    logger.info(
        "retrieval_completed",
        extra={
            "top_k": top_k,
            "threshold": similarity_threshold,
            "candidates": len(candidates),
            "above_threshold": len(result.chunks),
            "top_similarities": [round(c.similarity, 3) for c in candidates[:5]],
            "embed_ms": embed_ms,
            "search_ms": search_ms,
        },
    )
    return result
