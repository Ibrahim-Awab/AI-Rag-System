"""Phase 9 — context construction: labels, deduplication, token budget."""

from app.services.context_service import build_context, count_tokens, source_label
from app.services.retrieval_service import RetrievedChunk


def chunk(n: int, text: str, similarity: float = 0.5, **kwargs) -> RetrievedChunk:
    defaults = dict(document_id="doc", filename="handbook.pdf", file_type="pdf", page_number=n + 1, section_title=None)
    defaults.update(kwargs)
    return RetrievedChunk(chunk_id=f"doc_chunk_{n}", text=text, similarity=similarity, distance=1 - similarity,
                          above_threshold=True, chunk_index=n, **defaults)


def test_sources_are_numbered_and_labelled_in_order():
    context = build_context([chunk(3, "Annual leave is 25 days.", 0.8), chunk(0, "Sick leave needs a note.", 0.6)], 3000)
    assert [s.number for s in context.sources] == [1, 2]
    assert context.text == (
        "[Source 1] handbook.pdf — page 4\nAnnual leave is 25 days.\n\n"
        "[Source 2] handbook.pdf — page 1\nSick leave needs a note."
    )
    assert context.token_count > 0


def test_labels_per_file_type():
    assert source_label(chunk(0, "x", file_type="pptx", page_number=7)) == "handbook.pdf — slide 7"
    assert source_label(chunk(0, "x", file_type="xlsx", page_number=None, section_title="Q3")) == 'handbook.pdf — sheet "Q3"'
    assert source_label(chunk(0, "x", file_type="docx", page_number=None, section_title="Leave")) == 'handbook.pdf — section "Leave"'
    assert source_label(chunk(0, "x", file_type="txt", page_number=None)) == "handbook.pdf"


def test_duplicates_are_dropped():
    same_id = chunk(1, "Annual leave is 25 days per year.")
    near_copy = chunk(9, "Annual leave is 25 days per year!", filename="copy.pdf")  # same words, other file
    different = chunk(2, "Parking permits are issued at reception.")
    context = build_context([same_id, same_id, near_copy, different], 3000)
    assert [s.chunk.chunk_id for s in context.sources] == ["doc_chunk_1", "doc_chunk_2"]
    assert context.dropped_duplicates == 2


def test_normal_overlap_between_neighbours_is_not_a_duplicate():
    a = chunk(0, "Employees get 25 days of leave. Unused days may be carried over.")
    b = chunk(1, "Unused days may be carried over. Requests go through the HR portal two weeks ahead.")
    assert len(build_context([a, b], 3000).sources) == 2


def test_budget_stops_at_the_least_relevant_chunks():
    texts = [f"Chunk number {i} " + "word " * 100 for i in range(5)]   # ~105 tokens each
    context = build_context([chunk(i, t) for i, t in enumerate(texts)], max_context_tokens=250)
    assert [s.chunk.chunk_index for s in context.sources] == [0, 1]   # the two most relevant
    assert context.dropped_for_budget == 3
    assert context.token_count <= 250


def test_single_oversized_chunk_is_truncated_not_skipped():
    context = build_context([chunk(0, "word " * 2000)], max_context_tokens=100)
    assert len(context.sources) == 1
    assert context.sources[0].truncated
    assert context.token_count <= 100
    assert context.sources[0].text.endswith("…")


def test_empty_input():
    context = build_context([], 3000)
    assert context.is_empty and context.text == "" and context.token_count == 0


def test_count_tokens_with_unknown_model_falls_back():
    assert count_tokens("Employees are entitled to 25 days of paid annual leave.", "some-future-model") == 12


def test_unavailable_tokenizer_falls_back_to_an_estimate(monkeypatch):
    """Offline, tiktoken can't download its encoding: counting must degrade, not crash the request."""
    import tiktoken

    from app.services import context_service

    def offline(*args, **kwargs):
        raise ConnectionError("Temporary failure in name resolution")

    context_service._encoding.cache_clear()
    monkeypatch.setattr(tiktoken, "encoding_for_model", offline)
    monkeypatch.setattr(tiktoken, "get_encoding", offline)
    try:
        assert count_tokens("x" * 400, "gpt-4o-mini") == 100          # ~4 characters per token
        context = build_context([chunk(0, "word " * 2000)], max_context_tokens=100)
        assert context.sources[0].truncated and context.token_count <= 100
    finally:
        context_service._encoding.cache_clear()  # don't leak the fallback into other tests
