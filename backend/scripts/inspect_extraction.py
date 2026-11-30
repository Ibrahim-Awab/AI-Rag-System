"""
See exactly what Phases 2 and 3 produce for a file: raw extracted text vs cleaned text.

    cd backend
    python scripts/inspect_extraction.py path/to/document.pdf
    python scripts/inspect_extraction.py report.docx --max-chars 300
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

from app.core.exceptions import AppError  # noqa: E402
from app.services.extraction_service import extract_text  # noqa: E402
from app.services.preprocessing_service import clean_text, preprocess_sections  # noqa: E402
from app.utils.file_validation import get_file_type  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-chars", type=int, default=600, help="characters to show per section")
    args = parser.parse_args()

    try:
        file_type = get_file_type(args.path.name)
        result = extract_text(args.path, file_type)
    except AppError as exc:
        sys.exit(f"Error: {exc.message}")

    cleaned = preprocess_sections(result.sections, file_type)
    join = file_type in {"pdf", "txt"}
    print(f"{args.path.name}: type={file_type} page_count={result.page_count} "
          f"sections={len(result.sections)} kept_after_cleaning={len(cleaned)}\n")

    for i, section in enumerate(result.sections, start=1):
        location = f"page {section.page_number}" if section.page_number else ""
        title = f'"{section.section_title}"' if section.section_title else ""
        print(f"=== Section {i} {location} {title}".rstrip())
        print("--- raw:", repr(section.text[: args.max_chars]))
        print("--- clean:", repr(clean_text(section.text, join_wrapped_lines=join)[: args.max_chars]))
        print()


if __name__ == "__main__":
    main()
