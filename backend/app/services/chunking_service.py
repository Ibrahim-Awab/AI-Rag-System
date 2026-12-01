"""
Phase 4 — Text chunking.

Splits cleaned sections into overlapping chunks of at most `chunk_size`
characters. Why not embed whole documents? (see docs/technical-guide.md, Phase 4)
  - all-MiniLM-L6-v2 reads at most 256 tokens (~1,000 characters); the rest
    would be silently cut off and never be searchable,
  - one vector for many topics is a blurry average that matches no question well,
  - small chunks let us send the LLM only the relevant passages, and cite them.

The algorithm is a *recursive character splitter* (the same idea as
LangChain's RecursiveCharacterTextSplitter, written out so every step is visible):

  1. SPLIT  — cut the text at the coarsest separator it contains (paragraphs
              first, then lines, sentences, clauses, words). Any piece still
              longer than chunk_size is split again with the next, finer
              separator. Characters are the last resort.
  2. MERGE  — glue consecutive pieces back together until the next piece
              would exceed chunk_size, then start a new chunk.
  3. OVERLAP— each new chunk begins with the last ~chunk_overlap characters
              of the previous chunk, snapped to a sentence or word boundary,
              so a sentence cut at a boundary still appears whole somewhere.

Inspect the result for any file:  python scripts/inspect_chunks.py file.pdf
"""

import re
from dataclasses import dataclass

from app.services.extraction_service import ExtractedSection

# Coarsest -> finest. The separator stays attached to the end of the piece
# before it, so joining all pieces reproduces the original text exactly.
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

_SENTENCE_BOUNDARY = re.compile(r"[.!?]\s+")
_WHITESPACE = re.compile(r"\s+")


@dataclass
class Chunk:
    id: str             # "{document_id}_chunk_{chunk_index}" — deterministic, so re-indexing overwrites
    text: str
    document_id: str
    filename: str
    file_type: str
    chunk_index: int    # position within the whole document: 0, 1, 2, ...
    page_number: int | None
    section_title: str | None

    def metadata(self) -> dict[str, str | int]:
        """
        Metadata stored next to the vector in ChromaDB (Phase 6). Chroma only
        accepts str/int/float/bool values — no None — so missing values are omitted.
        """
        data: dict[str, str | int] = {
            "document_id": self.document_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "chunk_index": self.chunk_index,
            "char_count": len(self.text),
        }
        if self.page_number is not None:
            data["page_number"] = self.page_number
        if self.section_title:
            data["section_title"] = self.section_title
        return data


# --- Step 1: split into pieces ------------------------------------------------------

def _split_keeping_separator(text: str, separator: str) -> list[str]:
    """'A. B. C' split on '. ' -> ['A. ', 'B. ', 'C']  (separator kept on the left piece)."""
    parts = text.split(separator)
    pieces = [part + separator for part in parts[:-1]] + [parts[-1]]
    return [piece for piece in pieces if piece]


def _split_into_pieces(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split until every piece is <= chunk_size characters."""
    if len(text) <= chunk_size:
        return [text]

    # Use the first (coarsest) separator that actually occurs in the text.
    for level, separator in enumerate(separators):
        if separator == "" or separator in text:
            break

    if separator == "":
        # Last resort: one giant "word" (e.g. a long URL or a hash) — hard cut.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    finer_separators = separators[level + 1 :]
    pieces: list[str] = []
    for piece in _split_keeping_separator(text, separator):
        if len(piece) <= chunk_size:
            pieces.append(piece)
        else:
            pieces.extend(_split_into_pieces(piece, chunk_size, finer_separators))
    return pieces


# --- Step 3: overlap ------------------------------------------------------------------

def _overlap_tail(text: str, max_chars: int) -> str:
    """
    The end of `text` to repeat at the start of the next chunk: at most
    `max_chars` characters, starting at a clean boundary.

    Prefers starting right after a sentence end ("... carried over. |Requests
    must ..."); otherwise right after a space, so the overlap never begins
    mid-word. Returns "" if no clean boundary exists.
    """
    if max_chars <= 0:
        return ""
    tail = text[-max_chars:]
    if len(tail) == len(text):
        return tail  # the whole previous chunk fits — it already starts cleanly
    # Pieces keep their separator, so `tail` usually ENDS with ". " or " ".
    # A boundary inside that trailing whitespace would leave an empty overlap,
    # so only boundaries before the last real character count.
    content_end = len(tail.rstrip())
    for boundary in (_SENTENCE_BOUNDARY, _WHITESPACE):
        for match in boundary.finditer(tail):
            if match.end() < content_end:
                return tail[match.end() :]  # earliest boundary = longest clean overlap
    return ""


# --- Step 2: merge pieces into chunks ---------------------------------------------------

def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split one text into chunks of at most `chunk_size` characters, with up to
    `chunk_overlap` characters repeated between neighbours.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    if not text.strip():
        return []

    pieces = _split_into_pieces(text, chunk_size, SEPARATORS)

    chunks: list[str] = []
    current = ""             # chunk being built (raw, separators included)
    has_new_content = False  # False while `current` only holds overlap from the previous chunk
    for piece in pieces:
        if has_new_content and len(current) + len(piece) > chunk_size:
            chunks.append(current)
            # Room left for overlap once the next piece is added.
            room = chunk_size - len(piece)
            current = _overlap_tail(current, min(chunk_overlap, room))
            has_new_content = False
        current += piece
        has_new_content = True
    if has_new_content:
        chunks.append(current)

    # Separators at the edges ("\n\n", trailing spaces) carry no meaning on their own.
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def chunk_sections(
    sections: list[ExtractedSection],
    *,
    document_id: str,
    filename: str,
    file_type: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """
    Chunk every section separately — a chunk never spans two pages/slides/
    sheets, so each chunk has exactly one location to cite. `chunk_index`
    counts across the whole document.
    """
    chunks: list[Chunk] = []
    for section in sections:
        for text in split_text(section.text, chunk_size, chunk_overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{document_id}_chunk_{index}",
                    text=text,
                    document_id=document_id,
                    filename=filename,
                    file_type=file_type,
                    chunk_index=index,
                    page_number=section.page_number,
                    section_title=section.section_title,
                )
            )
    return chunks
