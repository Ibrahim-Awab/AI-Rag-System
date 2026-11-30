"""Phase 4 — chunking tests."""

import random
import re

import pytest

from app.services.chunking_service import Chunk, chunk_sections, split_text
from app.services.extraction_service import ExtractedSection

README_EXAMPLE = (
    "Annual Leave\n\nEmployees are entitled to 25 days of paid annual leave per calendar year. "
    "Unused days (max 5) may be carried over. Requests must be submitted at least two weeks in "
    "advance via the HR portal. Managers approve requests within 3 working days."
)


def words(text: str) -> list[str]:
    return text.split()


def make_text(seed: int, paragraphs: int = 8) -> str:
    """Deterministic pseudo-random prose: paragraphs of sentences of words."""
    rng = random.Random(seed)
    vocab = ["leave", "employee", "policy", "manager", "days", "request", "approval", "salary",
             "benefit", "insurance", "holiday", "contract", "notice", "period", "review"]
    paras = []
    for _ in range(paragraphs):
        sentences = []
        for _ in range(rng.randint(1, 8)):
            sentence = " ".join(rng.choice(vocab) for _ in range(rng.randint(4, 25)))
            sentences.append(sentence.capitalize() + rng.choice([".", ".", ".", "?", "!"]))
        paras.append(" ".join(sentences))
    return "\n\n".join(paras)


# --- Basics ------------------------------------------------------------------------------

def test_readme_example():
    assert split_text(README_EXAMPLE, chunk_size=200, chunk_overlap=50) == [
        "Annual Leave\n\nEmployees are entitled to 25 days of paid annual leave per calendar year. "
        "Unused days (max 5) may be carried over.",
        "Unused days (max 5) may be carried over. Requests must be submitted at least two weeks in "
        "advance via the HR portal. Managers approve requests within 3 working days.",
    ]


def test_short_text_is_one_chunk():
    assert split_text("Just one short sentence.", 800, 150) == ["Just one short sentence."]


@pytest.mark.parametrize("text", ["", "   ", "\n\n\n"])
def test_empty_text_gives_no_chunks(text):
    assert split_text(text, 800, 150) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


# --- Properties that must hold for any input ---------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("size,overlap", [(100, 0), (200, 50), (500, 100), (800, 150)])
def test_no_chunk_exceeds_chunk_size(seed, size, overlap):
    chunks = split_text(make_text(seed), size, overlap)
    assert chunks
    assert all(len(chunk) <= size for chunk in chunks)


@pytest.mark.parametrize("seed", range(5))
def test_without_overlap_no_text_is_lost_or_duplicated(seed):
    text = make_text(seed)
    chunks = split_text(text, 200, 0)
    assert words(" ".join(chunks)) == words(text)


@pytest.mark.parametrize("seed", range(5))
def test_with_overlap_every_sentence_appears_whole_in_some_chunk(seed):
    text = make_text(seed)
    chunks = split_text(text, 300, 80)
    for sentence in re.findall(r"[^.!?\n]+[.!?]", text):
        sentence = sentence.strip()
        if len(sentence) <= 300 - 80:  # short enough that overlap guarantees it stays whole
            assert any(sentence in chunk for chunk in chunks), sentence


@pytest.mark.parametrize("seed", range(5))
def test_chunks_never_start_or_end_mid_word(seed):
    text = make_text(seed)
    vocabulary = set(words(text))
    for chunk in split_text(text, 150, 40):
        assert set(words(chunk)) <= vocabulary  # every token is a complete original word


# --- Separator preference --------------------------------------------------------------------

def test_prefers_paragraph_boundaries():
    para1 = "First paragraph sentence one. " * 5   # ~150 chars
    para2 = "Second paragraph sentence two. " * 5
    chunks = split_text(f"{para1.strip()}\n\n{para2.strip()}", 200, 0)
    assert chunks == [para1.strip(), para2.strip()]


def test_falls_back_to_sentences_inside_a_long_paragraph():
    sentences = [f"Sentence number {i} has some words in it." for i in range(10)]
    chunks = split_text(" ".join(sentences), 100, 0)
    for chunk in chunks:
        assert chunk.endswith(".")  # every cut happened at a sentence end


def test_falls_back_to_words_when_there_is_no_punctuation():
    text = " ".join(["word"] * 100)  # 499 chars, no sentences
    chunks = split_text(text, 50, 0)
    assert all(len(c) <= 50 and set(c.split()) == {"word"} for c in chunks)


def test_hard_cut_for_a_single_giant_token():
    token = "x" * 250
    chunks = split_text(token, 100, 20)
    assert [len(c) for c in chunks] == [100, 100, 50]
    assert "".join(chunks) == token


# --- Overlap -----------------------------------------------------------------------------------

def shared_prefix_with_previous(previous: str, current: str) -> str:
    for length in range(min(len(previous), len(current)), 0, -1):
        if previous.endswith(current[:length]):
            return current[:length]
    return ""


def test_overlap_is_bounded_and_starts_at_a_word():
    # Sentences of <= ~100 chars, so there is always room for a 50-char overlap.
    text = " ".join(f"Sentence {i} talks about leave policy and approval rules." for i in range(30))
    chunks = split_text(text, 200, 50)
    assert len(chunks) > 2
    for previous, current in zip(chunks, chunks[1:]):
        overlap = shared_prefix_with_previous(previous, current)
        assert 0 < len(overlap) <= 50
        start = len(previous) - len(overlap)
        assert start == 0 or previous[start - 1].isspace()  # overlap begins at a word boundary


def test_no_overlap_when_next_piece_fills_the_chunk():
    long_sentence = "word " * 39 + "end."   # 199 chars
    chunks = split_text("Short intro sentence. " + long_sentence, 200, 50)
    assert chunks == ["Short intro sentence.", long_sentence]


def test_overlap_prefers_sentence_start():
    chunks = split_text(README_EXAMPLE, 200, 50)
    assert chunks[1].startswith("Unused days")  # begins at a sentence, not mid-sentence


def test_zero_overlap_shares_nothing():
    chunks = split_text(make_text(2), 200, 0)
    for previous, current in zip(chunks, chunks[1:]):
        assert not current.startswith(previous.split()[-1] + " ")


# --- chunk_sections: metadata ----------------------------------------------------------------------

def test_chunk_sections_metadata_and_global_index():
    sections = [
        ExtractedSection(text="Page one text. " * 30, page_number=1),        # ~450 chars -> several chunks
        ExtractedSection(text="Short page two.", page_number=2, section_title="Intro"),
    ]
    chunks = chunk_sections(
        sections, document_id="doc1", filename="a.pdf", file_type="pdf", chunk_size=200, chunk_overlap=40,
    )
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.id for c in chunks] == [f"doc1_chunk_{i}" for i in range(len(chunks))]
    assert {c.page_number for c in chunks[:-1]} == {1}
    last = chunks[-1]
    assert (last.page_number, last.section_title, last.text) == (2, "Intro", "Short page two.")


def test_chunks_never_cross_sections():
    sections = [ExtractedSection(text="Alpha text.", page_number=1), ExtractedSection(text="Beta text.", page_number=2)]
    chunks = chunk_sections(sections, document_id="d", filename="f", file_type="pdf", chunk_size=800, chunk_overlap=150)
    assert [c.text for c in chunks] == ["Alpha text.", "Beta text."]


def test_metadata_omits_missing_values_for_chroma():
    chunk = Chunk(id="d_chunk_0", text="hello", document_id="d", filename="f.txt", file_type="txt",
                  chunk_index=0, page_number=None, section_title=None)
    metadata = chunk.metadata()
    assert metadata == {"document_id": "d", "filename": "f.txt", "file_type": "txt", "chunk_index": 0, "char_count": 5}
    assert all(value is not None for value in metadata.values())
