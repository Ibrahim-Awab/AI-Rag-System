"""
Phase 3 — Text cleaning and preprocessing.

Extracted text is noisy: PDFs hard-wrap lines mid-sentence, split words with
hyphens, contain ligatures (ﬁ), non-breaking spaces and invisible characters.
Cleaning matters because:

- Embeddings (Phase 5): "Annual   Leave" and "Annual Leave" should look the
  same, and junk characters waste the model's 256-token input window.
- Chunking (Phase 4): the splitter prefers to cut at paragraph breaks ("\\n\\n"),
  so real paragraphs must be preserved and fake line breaks removed.
- Citations: excerpts shown to the user should be readable.

We deliberately do NOT lowercase, remove stop words or stem: transformer
models were trained on natural text and use case and small words as signal.
"""

import logging
import re
import unicodedata
from dataclasses import replace

from app.services.extraction_service import ExtractedSection

logger = logging.getLogger(__name__)

# File types whose line breaks are layout artefacts (hard wraps), not meaning.
# In DOCX/PPTX/XLSX every line break is intentional (paragraph, bullet, row).
_WRAPPED_LINE_TYPES = {"pdf", "txt"}

# Characters to delete: invisible formatting (soft hyphen, zero-width space,
# BOM, direction marks — Unicode category "Cf"), private-use glyphs ("Co"),
# and the replacement character produced by bad decoding.
_REMOVE_CATEGORIES = {"Cf", "Co", "Cs"}
_REPLACEMENT_CHAR = "�"

# "- item", "• item", "1. item", "2) item", "a) item"
_LIST_ITEM = re.compile(r"^([-–•*▪◦●]|\d{1,3}[.)]|[a-zA-Z][.)])\s")
_SENTENCE_END = (".", "!", "?", ",", ";")
# Small words that stay lowercase in Title Case headings.
_MINOR_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


def _remove_invisible_characters(text: str) -> str:
    kept = []
    for ch in text:
        if ch in "\n\t":
            kept.append(ch)
            continue
        category = unicodedata.category(ch)
        if category == "Cc" or category in _REMOVE_CATEGORIES or ch == _REPLACEMENT_CHAR:
            continue  # control characters (NUL, bell, ...) and invisible characters
        kept.append(ch)
    return "".join(kept)


def looks_like_heading(line: str) -> bool:
    """
    Heuristic: short, no sentence punctuation at the end, and Title Case or
    ALL CAPS. "Annual Leave" -> True; "Employees are entitled to 25 days of" -> False.
    """
    words = line.split()
    if not words or len(words) > 10 or len(line) > 80 or line.endswith(_SENTENCE_END):
        return False
    significant = [w for w in words if w[0].isalpha() and w.lower() not in _MINOR_WORDS]
    if not significant:
        return False
    capitalised = sum(1 for w in significant if w[0].isupper())
    return capitalised / len(significant) >= 0.6


def _join_wrapped_lines(paragraph: str) -> str:
    """
    Re-join lines that were broken only because the page was narrow:

        "Employees are entitled to 25 days of paid\\nannual leave per year."
     -> "Employees are entitled to 25 days of paid annual leave per year."

    A line break is kept when the next line is a list item or the current
    line looks like a heading.
    """
    lines = paragraph.split("\n")
    result = lines[0]
    for previous, line in zip(lines, lines[1:]):
        if _LIST_ITEM.match(line) or looks_like_heading(previous):
            result += "\n" + line
        else:
            result += " " + line
    return result


def clean_text(text: str, *, join_wrapped_lines: bool = False) -> str:
    """Apply all cleaning steps in order. Pure function: same input, same output."""
    # 1. Unicode compatibility normalisation: "ﬁ" -> "fi", full-width digits ->
    #    normal digits, non-breaking space -> space.
    text = unicodedata.normalize("NFKC", text)
    # 2. One kind of line ending.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 3. Remove control and invisible characters (keeps \n and \t).
    text = _remove_invisible_characters(text)
    # 4. Tabs and runs of spaces -> one space; trim every line.
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    # 5. Re-join words hyphenated across a line break: "employ-\nees" -> "employees".
    #    Only lowercase-to-lowercase, so "COVID-\n19" and "Jean-\nPaul" stay untouched.
    #    (Trade-off: a genuine compound like "well-\nknown" becomes "wellknown".)
    if join_wrapped_lines:
        text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    # 6. Collapse 3+ newlines into one blank line (= one paragraph break).
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 7. Re-join hard-wrapped lines inside each paragraph.
    if join_wrapped_lines:
        text = "\n\n".join(_join_wrapped_lines(p) for p in text.split("\n\n"))
    return text.strip()


def preprocess_sections(sections: list[ExtractedSection], file_type: str) -> list[ExtractedSection]:
    """
    Clean every section and drop the ones that end up empty (blank pages,
    image-only slides). Metadata (page number, title) is kept unchanged.
    """
    join = file_type in _WRAPPED_LINE_TYPES
    cleaned = []
    for section in sections:
        text = clean_text(section.text, join_wrapped_lines=join)
        if text:
            title = clean_text(section.section_title) if section.section_title else None
            cleaned.append(replace(section, text=text, section_title=title or None))

    skipped = len(sections) - len(cleaned)
    if skipped:
        logger.info("empty_sections_skipped", extra={"count": skipped, "file_type": file_type})
    return cleaned
