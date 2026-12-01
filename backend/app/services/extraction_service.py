"""
Phase 2 — Text extraction.

Turns a stored file into a list of `ExtractedSection`s: plain text plus the
location it came from. The location is what later lets an answer cite
"employee_handbook.pdf, page 4".

    Format  Library        One section =        page_number      section_title
    ------  -------------  -------------------  ---------------  -------------------
    PDF     PyMuPDF        page                 page (1-based)   –
    DOCX    python-docx    heading-delimited    –                the heading text
                           block
    PPTX    python-pptx    slide                slide (1-based)  slide title
    XLSX    pandas         sheet                –                sheet name
    TXT     built-in       whole file           –                –

This module only extracts. Cleaning (whitespace, broken lines...) is Phase 3,
in preprocessing_service.py, so each step can be inspected separately:

    python scripts/inspect_extraction.py path/to/file.pdf
"""

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import docx
import pandas as pd
import pptx
import pymupdf
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pptx.enum.shapes import MSO_SHAPE_TYPE

from app.core.exceptions import ExtractionError

logger = logging.getLogger(__name__)

# A PDF averaging fewer extracted characters per page than this is almost
# certainly scanned images with no text layer (see "Scanned PDFs" in docs/technical-guide.md).
MIN_CHARS_PER_PDF_PAGE = 20


@dataclass
class ExtractedSection:
    text: str
    page_number: int | None = None   # PDF page / PPTX slide, 1-based
    section_title: str | None = None  # DOCX heading / PPTX slide title / XLSX sheet name


@dataclass
class ExtractionResult:
    sections: list[ExtractedSection]
    # Pages (PDF), slides (PPTX) or sheets (XLSX); None where "pages" don't exist.
    page_count: int | None


def extract_text(path: Path, file_type: str, *, max_excel_rows: int = 5000) -> ExtractionResult:
    """Dispatch to the extractor for `file_type`. Raises ExtractionError on failure."""
    extractors = {
        "pdf": _extract_pdf,
        "docx": _extract_docx,
        "pptx": _extract_pptx,
        "xlsx": lambda p: _extract_xlsx(p, max_rows=max_excel_rows),
        "txt": _extract_txt,
    }
    if file_type not in extractors:
        raise ExtractionError(f"No extractor for file type '{file_type}'.")
    try:
        result = extractors[file_type](path)
    except ExtractionError:
        raise
    except Exception as exc:
        # Parsing libraries raise many different exception types for broken
        # files; translate all of them into one domain error for the user.
        logger.warning("extraction_library_error", extra={"file_type": file_type, "error": repr(exc)})
        raise ExtractionError(
            f"The {file_type.upper()} file could not be read. It may be corrupt."
        ) from exc

    if not any(section.text.strip() for section in result.sections):
        raise ExtractionError("No extractable text was found in this document.")
    return result


# --- PDF ------------------------------------------------------------------------------

def _extract_pdf(path: Path) -> ExtractionResult:
    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ExtractionError("This PDF is password-protected. Remove the password and upload it again.")

        sections = []
        for index, page in enumerate(document):
            # sort=True orders text blocks top-to-bottom, left-to-right, which
            # keeps reading order sensible for multi-column layouts.
            text = page.get_text("text", sort=True)
            sections.append(ExtractedSection(text=text, page_number=index + 1))
        page_count = document.page_count

    total_chars = sum(len(s.text.strip()) for s in sections)
    if page_count and total_chars / page_count < MIN_CHARS_PER_PDF_PAGE:
        raise ExtractionError(
            "This PDF appears to be scanned (it has no text layer). OCR is not enabled."
        )
    return ExtractionResult(sections=sections, page_count=page_count)


# --- DOCX -----------------------------------------------------------------------------

def _is_section_heading(paragraph: DocxParagraph) -> bool:
    """Start a new section at Title / Heading 1 / Heading 2 paragraphs."""
    style_name = paragraph.style.name if paragraph.style is not None else ""
    return style_name in {"Title", "Heading 1", "Heading 2"} and bool(paragraph.text.strip())


def _docx_table_to_text(table: DocxTable) -> str:
    """Serialise a table row by row: 'cell | cell | cell'."""
    lines = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = " ".join(cell.text.split())
            # python-docx repeats a merged cell once per column it spans.
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_docx(path: Path) -> ExtractionResult:
    """
    DOCX files have no fixed pages (Word computes page breaks when rendering),
    so we split at headings instead and remember the heading for citations.
    Paragraphs are separated by blank lines so Phase 3 keeps them apart.
    """
    document = docx.Document(str(path))
    sections: list[ExtractedSection] = []
    current_title: str | None = None
    current_blocks: list[str] = []

    def flush() -> None:
        if current_blocks:
            sections.append(ExtractedSection(text="\n\n".join(current_blocks), section_title=current_title))

    # iter_inner_content() yields paragraphs AND tables in document order.
    for block in document.iter_inner_content():
        if isinstance(block, DocxParagraph):
            if _is_section_heading(block):
                flush()
                current_title, current_blocks = block.text.strip(), []
            if block.text.strip():
                current_blocks.append(block.text)
        elif isinstance(block, DocxTable):
            table_text = _docx_table_to_text(block)
            if table_text:
                current_blocks.append(table_text)
    flush()
    return ExtractionResult(sections=sections, page_count=None)


# --- PPTX -----------------------------------------------------------------------------

def _pptx_shape_texts(shapes) -> list[str]:
    """Text from text boxes, tables and (recursively) grouped shapes."""
    texts = []
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            texts.extend(_pptx_shape_texts(shape.shapes))
        elif shape.has_text_frame:
            # One line per paragraph (bullet point).
            lines = [p.text for p in shape.text_frame.paragraphs if p.text.strip()]
            if lines:
                texts.append("\n".join(lines))
        elif getattr(shape, "has_table", False) and shape.has_table:
            rows = []
            for row in shape.table.rows:
                cells = [" ".join(c.text.split()) for c in row.cells]
                if any(cells):
                    rows.append(" | ".join(c for c in cells if c))
            if rows:
                texts.append("\n".join(rows))
    return texts


def _extract_pptx(path: Path) -> ExtractionResult:
    presentation = pptx.Presentation(str(path))
    sections = []
    for index, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        title = title_shape.text.strip() if title_shape is not None and title_shape.text.strip() else None
        blocks = _pptx_shape_texts(slide.shapes)
        # Speaker notes often contain the actual explanation behind terse bullets.
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                blocks.append(f"Notes: {notes}")
        sections.append(
            ExtractedSection(text="\n\n".join(blocks), page_number=index, section_title=title)
        )
    return ExtractionResult(sections=sections, page_count=len(presentation.slides))


# --- XLSX -----------------------------------------------------------------------------

def _format_cell(value) -> str:
    """Readable cell text: 25.0 -> '25', dates without a midnight time, etc."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))  # pandas turns ints into floats in columns with blanks
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    return " ".join(str(value).split())


def _is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _extract_xlsx(path: Path, max_rows: int) -> ExtractionResult:
    """
    Each row becomes one line of "Header: value" pairs, e.g.

        Leave type: Annual leave; Days: 25; Carry over: 5

    Repeating the column header on every row keeps each line meaningful on its
    own — after chunking, a row may end up far away from the header row.
    """
    # sheet_name=None -> {sheet name: DataFrame} for every sheet.
    # The first row is treated as the header row.
    sheets: dict[str, pd.DataFrame] = pd.read_excel(
        path, sheet_name=None, engine="openpyxl", nrows=max_rows
    )
    sections = []
    for sheet_name, frame in sheets.items():
        frame = frame.dropna(how="all").dropna(axis=1, how="all")  # drop empty rows/columns
        if frame.empty:
            continue
        if len(frame) >= max_rows:
            logger.warning("excel_rows_truncated", extra={"sheet": sheet_name, "max_rows": max_rows})

        headers = [
            f"Column {i + 1}" if str(name).startswith("Unnamed:") else _format_cell(name)
            for i, name in enumerate(frame.columns)
        ]
        lines = []
        for row in frame.itertuples(index=False):
            pairs = [f"{h}: {_format_cell(v)}" for h, v in zip(headers, row) if not _is_blank(v)]
            if pairs:
                lines.append("; ".join(pairs))
        sections.append(ExtractedSection(text="\n".join(lines), section_title=str(sheet_name)))
    return ExtractionResult(sections=sections, page_count=len(sheets))


# --- TXT ------------------------------------------------------------------------------

def _extract_txt(path: Path) -> ExtractionResult:
    """
    Text files don't declare their encoding, so we try the likely ones in order.
    'utf-8-sig' is UTF-8 that also strips a BOM; 'latin-1' maps every byte to
    a character so it never fails (worst case: a few odd characters).
    """
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    return ExtractionResult(sections=[ExtractedSection(text=text)], page_count=None)
