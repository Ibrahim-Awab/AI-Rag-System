"""
Suggested questions for the chat's empty state.

Generated ONCE per document, at the end of processing, and stored on the
document row — never on the request path, so opening the chat is instant
and free.

  - With an LLM configured: one small call asking for 3 questions that the
    document's opening chunks can answer.
  - Otherwise (or if that call fails): questions built from the document's
    headings, e.g. "What does hr_policy.txt say about Annual Leave?".

Suggestions are a convenience: nothing here may ever fail a document.
"""

import logging
import re

from app.services.chunking_service import Chunk
from app.services.extraction_service import ExtractedSection
from app.services.llm_service import LLMProvider
from app.services.preprocessing_service import looks_like_heading

logger = logging.getLogger(__name__)

MAX_SUGGESTIONS = 3
_EXCERPT_CHARS = 2500  # how much of the document's beginning the LLM sees

_SUGGESTION_PROMPT = """Here are excerpts from the document "{filename}":

\"\"\"
{excerpts}
\"\"\"

Write {count} short, natural questions a reader might ask that these excerpts clearly answer.
Rules: one question per line, no numbering, no quotes, each under 15 words."""


def headings_from_sections(sections: list[ExtractedSection]) -> list[str]:
    """
    Section titles (DOCX headings, slide titles, sheet names), or — for sections
    without a title (PDF pages, TXT) — lines that look like headings. Titled
    sections are not scanned line by line: a spreadsheet row such as
    "Leave type: Annual; Days: 25" would pass the capitalisation heuristic.
    """
    found: list[str] = []
    for section in sections:
        if section.section_title:
            candidates = [section.section_title]
        else:
            candidates = [line for line in section.text.split("\n") if looks_like_heading(line.strip())]
        for heading in candidates:
            heading = heading.strip().rstrip(":")
            if heading and heading.lower() not in {h.lower() for h in found}:
                found.append(heading)
    return found


def heuristic_suggestions(sections: list[ExtractedSection], filename: str) -> list[str]:
    headings = headings_from_sections(sections)
    # The first heading is often the document title ("Employee Handbook 2026"),
    # which makes a vague question; prefer the later, topical ones when there are enough.
    if len(headings) > MAX_SUGGESTIONS:
        headings = headings[1:]
    questions = [f"What does {filename} say about {heading}?" for heading in headings[:MAX_SUGGESTIONS]]
    return questions or [f"What is {filename} about?", f"What are the key points in {filename}?"]


def _parse_llm_questions(text: str) -> list[str]:
    questions = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if line.endswith("?") and 3 <= len(line.split()) <= 25:
            questions.append(line)
    return questions[:MAX_SUGGESTIONS]


def llm_suggestions(chunks: list[Chunk], filename: str, provider: LLMProvider) -> list[str]:
    excerpts, used = [], 0
    for chunk in chunks:
        if used + len(chunk.text) > _EXCERPT_CHARS and excerpts:
            break
        excerpts.append(chunk.text)
        used += len(chunk.text)
    prompt = _SUGGESTION_PROMPT.format(filename=filename, excerpts="\n\n".join(excerpts), count=MAX_SUGGESTIONS)
    result = provider.generate([{"role": "user", "content": prompt}])
    return _parse_llm_questions(result.answer)


def suggest_questions(
    sections: list[ExtractedSection],
    chunks: list[Chunk],
    filename: str,
    provider: LLMProvider | None,
) -> list[str]:
    """Best effort: LLM suggestions if possible, heading-based otherwise. Never raises."""
    if provider is not None and provider.is_configured():
        try:
            questions = llm_suggestions(chunks, filename, provider)
            if questions:
                return questions
        except Exception as exc:  # any failure -> fall back, never fail the document
            logger.warning("llm_suggestions_failed", extra={"document_filename": filename, "error": repr(exc)})
    try:
        return heuristic_suggestions(sections, filename)
    except Exception:
        logger.exception("heuristic_suggestions_failed")
        return []
