"""
Phases 7–8 — retrieval tests: real ChromaDB, FakeEmbeddingModel (bag of words),
so texts sharing words are similar. One `slow` test uses the real model.
"""

import pytest

from app.db.database import get_connection, init_db
from app.db.repositories import DocumentRepository
from app.services import embedding_service, retrieval_service, vector_store_service
from app.services.chunking_service import Chunk

TEXTS = {
    "hr": ["annual leave is 25 days per year", "sick leave needs a doctor note", "parking permits at reception"],
    "it": ["reset your password on the portal", "laptops are replaced every three years"],
}


def index(settings, texts: dict[str, list[str]] = TEXTS) -> None:
    for document_id, chunk_texts in texts.items():
        chunks = [
            Chunk(id=f"{document_id}_chunk_{i}", text=t, document_id=document_id, filename=f"{document_id}.pdf",
                  file_type="pdf", chunk_index=i, page_number=i + 1, section_title=None)
            for i, t in enumerate(chunk_texts)
        ]
        vectors = embedding_service.embed_texts(chunk_texts, model_name=settings.embedding_model_name)
        vector_store_service.add_chunks(chunks, vectors, settings)


def test_best_match_first_with_metadata(settings):
    index(settings)
    result = retrieval_service.retrieve("how many days of annual leave", settings, top_k=3, similarity_threshold=0.0)
    best = result.candidates[0]
    assert best.text == "annual leave is 25 days per year"
    assert (best.document_id, best.filename, best.page_number, best.chunk_index) == ("hr", "hr.pdf", 1, 0)
    similarities = [c.similarity for c in result.candidates]
    assert similarities == sorted(similarities, reverse=True)


def test_similarity_is_one_minus_distance_and_matches_numpy(settings):
    index(settings)
    result = retrieval_service.retrieve("leave days", settings, top_k=5, similarity_threshold=0.0, verify_with_numpy=True)
    for c in result.candidates:
        assert c.similarity == pytest.approx(1 - c.distance)
        assert c.numpy_similarity == pytest.approx(c.similarity, abs=1e-5)  # Chroma's math == our math


def test_top_k_limits_candidates(settings):
    index(settings)
    assert len(retrieval_service.retrieve("leave", settings, top_k=2, similarity_threshold=0.0).candidates) == 2
    # Asking for more than exist simply returns everything.
    assert len(retrieval_service.retrieve("leave", settings, top_k=20, similarity_threshold=0.0).candidates) == 5


def test_threshold_keeps_candidates_but_flags_them(settings):
    index(settings)
    result = retrieval_service.retrieve("annual leave days", settings, top_k=5, similarity_threshold=0.3)
    assert len(result.candidates) == 5                          # everything Chroma returned is kept for inspection
    assert all(c.similarity >= 0.3 for c in result.chunks)      # only these go to the LLM
    assert all(c.similarity < 0.3 for c in result.candidates if not c.above_threshold)
    assert 0 < len(result.chunks) < 5


def test_unrelated_question_passes_nothing_through(settings):
    index(settings)
    result = retrieval_service.retrieve("quantum chromodynamics", settings, top_k=5, similarity_threshold=0.3)
    assert len(result.candidates) == 5   # top-K ALWAYS returns K, relevant or not...
    assert result.chunks == []           # ...which is exactly why the threshold exists


def test_document_filter(settings):
    index(settings)
    result = retrieval_service.retrieve("leave password", settings, top_k=5, similarity_threshold=0.0, document_ids=["it"])
    assert {c.document_id for c in result.candidates} == {"it"}


def test_empty_filter_means_nothing_searchable(settings):
    index(settings)
    assert retrieval_service.retrieve("leave", settings, top_k=5, similarity_threshold=0.0, document_ids=[]).candidates == []


def test_empty_store_returns_no_candidates(settings):
    assert retrieval_service.retrieve("anything", settings, top_k=5, similarity_threshold=0.0).candidates == []


def test_resolve_document_filter_only_keeps_ready_documents(settings):
    init_db(settings.sqlite_path)
    conn = get_connection(settings.sqlite_path)
    repo = DocumentRepository(conn)
    for doc_id, status in [("ready1", "ready"), ("busy", "processing"), ("broken", "failed")]:
        repo.create(document_id=doc_id, filename="f", stored_path="p", file_type="txt", size_bytes=1, content_hash=doc_id)
        if status == "ready":
            repo.mark_ready(doc_id, chunk_count=1, page_count=None, chunk_size=800, chunk_overlap=150)
        elif status == "failed":
            repo.mark_failed(doc_id, "x")
    resolve = retrieval_service.resolve_document_filter
    assert resolve(conn, None) is None and resolve(conn, []) is None          # no selection = all documents
    assert resolve(conn, ["ready1", "busy", "broken", "unknown", "ready1"]) == ["ready1"]
    assert resolve(conn, ["busy"]) == []                                         # selection, but nothing searchable
    conn.close()


@pytest.mark.slow
def test_real_model_finds_the_answer_by_meaning(settings):
    index(settings, {"handbook": [
        "Employees are entitled to 25 days of paid annual leave per calendar year.",
        "A doctor's note is required after three consecutive days of sick leave.",
        "Parking permits are issued by the facilities team at reception.",
        "The office is closed on public holidays.",
    ]})
    result = retrieval_service.retrieve(
        "How many vacation days do I get?", settings, top_k=4, similarity_threshold=0.3, verify_with_numpy=True
    )
    assert result.candidates[0].text.startswith("Employees are entitled to 25 days")
    assert "Parking" not in " ".join(c.text for c in result.chunks)  # filtered by the threshold
    assert all(c.numpy_similarity == pytest.approx(c.similarity, abs=1e-5) for c in result.candidates)
