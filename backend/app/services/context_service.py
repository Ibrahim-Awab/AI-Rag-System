"""
Phase 9 — Context construction.

Turns retrieved chunks into ONE labelled block of text for the LLM prompt:

    [Source 1] employee_handbook.pdf — page 4
    Annual Leave
    Employees are entitled to 25 days of paid annual leave...

    [Source 2] it_guide.docx — section "Passwords"
    ...

Three jobs:
  1. Deduplicate — overlapping or re-uploaded chunks shouldn't be sent twice.
  2. Budget      — stay within `max_context_tokens`, adding chunks in relevance
                   order, so if anything is cut it's the least relevant part.
  3. Label       — number every source so the LLM can cite [Source N] and the
                   UI can link each citation back to the exact chunk.
"""

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache

from app.services.retrieval_service import RetrievedChunk

logger = logging.getLogger(__name__)

# A chunk whose words are at least this fraction contained in an already-
# selected, more relevant chunk adds (almost) nothing new.
DUPLICATE_OVERLAP_RATIO = 0.9


# Rough English average, used only if the real tokenizer is unavailable.
_CHARS_PER_TOKEN_ESTIMATE = 4


@lru_cache
def _encoding(model: str):
    """
    The tokenizer OpenAI uses for `model`, or None if it can't be loaded.

    tiktoken knows current model names; for unknown/new names we use o200k_base
    (the GPT-4o family's encoding). On first use tiktoken DOWNLOADS the encoding
    file — without network access that fails, and token counting must not take
    the whole chat request down with it (found while testing the Docker image),
    so callers fall back to an estimate. The result, including None, is cached.
    """
    import tiktoken

    try:
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("o200k_base")
    except Exception as exc:  # network error, corrupt cache, ...
        logger.warning("tokenizer_unavailable_using_estimate", extra={"model": model, "error": repr(exc)})
        return None


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Number of LLM tokens in `text` (NOT the same tokenizer as the embedding model)."""
    encoding = _encoding(model)
    if encoding is None:
        return max(1, len(text) // _CHARS_PER_TOKEN_ESTIMATE) if text else 0
    return len(encoding.encode(text))


def _truncate_to_tokens(text: str, max_tokens: int, model: str) -> str:
    encoding = _encoding(model)
    if encoding is None:
        return text[: max_tokens * _CHARS_PER_TOKEN_ESTIMATE].rstrip() + " …"
    return encoding.decode(encoding.encode(text)[:max_tokens]).rstrip() + " …"


@dataclass
class ContextSource:
    number: int              # the N in [Source N]
    chunk: RetrievedChunk
    label: str               # e.g. "employee_handbook.pdf — page 4"
    text: str                # chunk text as included (may be truncated)
    truncated: bool = False


@dataclass
class BuiltContext:
    text: str                                   # the formatted block that goes into the prompt
    sources: list[ContextSource] = field(default_factory=list)
    token_count: int = 0
    dropped_duplicates: int = 0
    dropped_for_budget: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.sources


def source_label(chunk: RetrievedChunk) -> str:
    """Human-readable location, adapted to the file type."""
    if chunk.file_type == "pptx" and chunk.page_number:
        location = f"slide {chunk.page_number}"
    elif chunk.page_number:
        location = f"page {chunk.page_number}"
    elif chunk.file_type == "xlsx" and chunk.section_title:
        location = f'sheet "{chunk.section_title}"'
    elif chunk.section_title:
        location = f'section "{chunk.section_title}"'
    else:
        location = None
    return f"{chunk.filename} — {location}" if location else chunk.filename


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _is_near_duplicate(candidate: RetrievedChunk, selected: list[RetrievedChunk]) -> bool:
    words = _words(candidate.text)
    if not words:
        return True
    return any(
        len(words & _words(chosen.text)) / len(words) >= DUPLICATE_OVERLAP_RATIO for chosen in selected
    )


def build_context(chunks: list[RetrievedChunk], max_context_tokens: int, model: str = "gpt-4o-mini") -> BuiltContext:
    """
    `chunks` must already be filtered by the similarity threshold and sorted
    by similarity (best first) — RetrievalResult.chunks is exactly that.
    """
    # 1. Deduplicate (exact IDs, then near-identical text).
    unique: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    dropped_duplicates = 0
    for chunk in chunks:
        if chunk.chunk_id in seen_ids or _is_near_duplicate(chunk, unique):
            dropped_duplicates += 1
            continue
        seen_ids.add(chunk.chunk_id)
        unique.append(chunk)

    # 2 + 3. Label and add in relevance order until the budget is used up.
    sources: list[ContextSource] = []
    blocks: list[str] = []
    used_tokens = 0
    dropped_for_budget = 0
    for chunk in unique:
        number = len(sources) + 1
        label = source_label(chunk)
        header = f"[Source {number}] {label}\n"
        block_tokens = count_tokens(header + chunk.text + "\n\n", model)
        text, truncated = chunk.text, False

        if used_tokens + block_tokens > max_context_tokens:
            if sources:
                # Stop rather than skip ahead to smaller chunks: whatever we add
                # next would be less relevant than what we just couldn't fit.
                dropped_for_budget = len(unique) - len(sources)
                break
            # The single most relevant chunk is bigger than the whole budget:
            # include its beginning rather than nothing at all.
            room = max_context_tokens - count_tokens(header, model) - 5
            text, truncated = _truncate_to_tokens(chunk.text, max(room, 1), model), True
            block_tokens = count_tokens(header + text + "\n\n", model)

        sources.append(ContextSource(number=number, chunk=chunk, label=label, text=text, truncated=truncated))
        blocks.append(header + text)
        used_tokens += block_tokens

    context = BuiltContext(
        text="\n\n".join(blocks),
        sources=sources,
        token_count=used_tokens,
        dropped_duplicates=dropped_duplicates,
        dropped_for_budget=dropped_for_budget,
    )
    logger.info(
        "context_built",
        extra={
            "sources": len(sources),
            "context_tokens": used_tokens,
            "max_context_tokens": max_context_tokens,
            "dropped_duplicates": dropped_duplicates,
            "dropped_for_budget": dropped_for_budget,
        },
    )
    return context
