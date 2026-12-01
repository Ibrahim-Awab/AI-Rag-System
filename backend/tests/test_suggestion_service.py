"""Suggested questions: heading-based fallback and LLM parsing."""

from app.core.exceptions import LLMRateLimitError
from app.services.extraction_service import ExtractedSection
from app.services.suggestion_service import _parse_llm_questions, heuristic_suggestions, suggest_questions
from tests.conftest import FakeLLM


def test_headings_from_titles_and_heading_lines():
    sections = [
        ExtractedSection(text="Employee Handbook\n\nWelcome text.", page_number=1),
        ExtractedSection(text="Annual Leave\nEmployees get 25 days.", page_number=2),
        ExtractedSection(text="Leave Type: Annual; Days: 25", section_title="Holidays"),  # xlsx: rows not scanned
        ExtractedSection(text="Sick Leave\nA note is needed.", page_number=3),
    ]
    # 4 headings found; the first (usually the document title) is skipped.
    assert heuristic_suggestions(sections, "h.pdf") == [
        "What does h.pdf say about Annual Leave?",
        "What does h.pdf say about Holidays?",
        "What does h.pdf say about Sick Leave?",
    ]


def test_generic_questions_when_no_headings():
    sections = [ExtractedSection(text="just some plain lowercase prose without headings.")]
    assert heuristic_suggestions(sections, "notes.txt") == [
        "What is notes.txt about?", "What are the key points in notes.txt?"
    ]


def test_parse_llm_questions():
    text = "1. How many leave days are there?\n- Who approves requests?\nNot a question\n\"What is the notice period?\""
    assert _parse_llm_questions(text) == [
        "How many leave days are there?", "Who approves requests?", "What is the notice period?"
    ]


def test_llm_used_when_configured(fake_embedding_model):
    llm = FakeLLM()
    llm.answer = "How many leave days are there?\nWho approves requests?\nWhat is the notice period?"
    from app.services.chunking_service import Chunk
    chunks = [Chunk(id="d_chunk_0", text="Leave text", document_id="d", filename="h.pdf", file_type="pdf",
                    chunk_index=0, page_number=1, section_title=None)]
    assert suggest_questions([], chunks, "h.pdf", llm)[0] == "How many leave days are there?"
    assert "Leave text" in llm.calls[0][0]["content"]


def test_llm_failure_falls_back_to_headings():
    llm = FakeLLM()
    llm.error = LLMRateLimitError()
    sections = [ExtractedSection(text="Annual Leave\nText.", page_number=1)]
    assert suggest_questions(sections, [], "h.pdf", llm) == ["What does h.pdf say about Annual Leave?"]


def test_no_provider_uses_headings():
    sections = [ExtractedSection(text="Annual Leave\nText.", page_number=1)]
    assert suggest_questions(sections, [], "h.pdf", None) == ["What does h.pdf say about Annual Leave?"]
