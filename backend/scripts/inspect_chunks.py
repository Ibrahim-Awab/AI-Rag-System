"""
See what Phase 4 produces: every chunk with its metadata, length and the
overlap it shares with the previous chunk.

    cd backend
    python scripts/inspect_chunks.py path/to/document.pdf
    python scripts/inspect_chunks.py notes.txt --chunk-size 300 --chunk-overlap 60
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

from app.core.exceptions import AppError  # noqa: E402
from app.services.chunking_service import chunk_sections  # noqa: E402
from app.services.extraction_service import extract_text  # noqa: E402
from app.services.preprocessing_service import preprocess_sections  # noqa: E402
from app.utils.file_validation import get_file_type  # noqa: E402


def shared_overlap(previous: str, current: str) -> str:
    """Longest end of `previous` that is also the start of `current`."""
    for length in range(min(len(previous), len(current)), 0, -1):
        if previous.endswith(current[:length]):
            return current[:length]
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    args = parser.parse_args()

    try:
        file_type = get_file_type(args.path.name)
        sections = preprocess_sections(extract_text(args.path, file_type).sections, file_type)
        chunks = chunk_sections(
            sections, document_id="DOC", filename=args.path.name, file_type=file_type,
            chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        )
    except (AppError, ValueError) as exc:
        sys.exit(f"Error: {getattr(exc, 'message', exc)}")

    lengths = [len(c.text) for c in chunks]
    print(f"{args.path.name}: {len(sections)} sections -> {len(chunks)} chunks "
          f"(size={args.chunk_size}, overlap={args.chunk_overlap}); "
          f"chars min/avg/max = {min(lengths)}/{sum(lengths) // len(lengths)}/{max(lengths)}\n")

    previous = None
    for chunk in chunks:
        print(f"=== {chunk.id}  {chunk.metadata()}")
        same_section = previous is not None and previous.page_number == chunk.page_number \
            and previous.section_title == chunk.section_title
        overlap = shared_overlap(previous.text, chunk.text) if same_section else ""
        if overlap:
            print(f"[overlap {len(overlap)} chars] {overlap!r}")
        print(chunk.text)
        print()
        previous = chunk


if __name__ == "__main__":
    main()
