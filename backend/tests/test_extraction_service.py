"""Phase 2 — extraction tests. Files are generated in memory (see sample_files.py)."""

import io
from datetime import datetime

import docx
import openpyxl
import pptx
import pymupdf
import pytest
from pptx.util import Inches

from app.core.exceptions import ExtractionError
from app.services.extraction_service import extract_text
from tests.sample_files import make_pdf, make_pptx, make_txt, make_xlsx


def write(tmp_path, name: str, content: bytes):
    path = tmp_path / name
    path.write_bytes(content)
    return path


# --- PDF ------------------------------------------------------------------------------

def test_pdf_one_section_per_page_with_page_numbers(tmp_path):
    path = write(tmp_path, "a.pdf", make_pdf(["Annual leave is 25 days per year.", "Sick leave requires a note."]))
    result = extract_text(path, "pdf")
    assert result.page_count == 2
    assert [s.page_number for s in result.sections] == [1, 2]
    assert "Annual leave is 25 days" in result.sections[0].text
    assert "Sick leave" in result.sections[1].text


def test_pdf_blank_pages_are_kept_for_now(tmp_path):
    # Extraction reports every page; empty ones are dropped in Phase 3.
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Page one has plenty of real text on it.")
    document.new_page()  # blank
    document.new_page().insert_text((72, 72), "Page three also has real text in it.")
    result = extract_text(write(tmp_path, "a.pdf", document.tobytes()), "pdf")
    assert [s.page_number for s in result.sections] == [1, 2, 3]
    assert result.sections[1].text.strip() == ""


def test_scanned_pdf_is_detected(tmp_path):
    document = pymupdf.open()
    for _ in range(3):
        document.new_page()  # no text layer, like a scan
    with pytest.raises(ExtractionError, match="scanned"):
        extract_text(write(tmp_path, "scan.pdf", document.tobytes()), "pdf")


def test_password_protected_pdf(tmp_path):
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Top secret content here.")
    content = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="owner")
    with pytest.raises(ExtractionError, match="password"):
        extract_text(write(tmp_path, "locked.pdf", content), "pdf")


def test_corrupt_pdf(tmp_path):
    with pytest.raises(ExtractionError, match="could not be read"):
        extract_text(write(tmp_path, "bad.pdf", b"%PDF-1.7 this is not really a pdf"), "pdf")


# --- DOCX -----------------------------------------------------------------------------

def test_docx_splits_sections_at_headings_and_keeps_tables(tmp_path):
    document = docx.Document()
    document.add_paragraph("Introductory text before any heading.")
    document.add_heading("Annual Leave", level=1)
    document.add_paragraph("Employees get 25 days.")
    table = document.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Type", "Days"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text = "Annual", "25"
    document.add_heading("Sick Leave", level=2)
    document.add_paragraph("A doctor's note is required after 3 days.")
    document.add_heading("Minor detail", level=3)  # level 3 does NOT start a new section
    document.add_paragraph("Still part of Sick Leave.")
    buffer = io.BytesIO()
    document.save(buffer)

    result = extract_text(write(tmp_path, "a.docx", buffer.getvalue()), "docx")
    titles = [s.section_title for s in result.sections]
    assert titles == [None, "Annual Leave", "Sick Leave"]
    annual = result.sections[1].text
    assert annual.startswith("Annual Leave")          # heading text is kept in the section
    assert "Type | Days\nAnnual | 25" in annual       # table serialised row by row
    assert "Still part of Sick Leave." in result.sections[2].text
    assert result.page_count is None                  # DOCX has no fixed pages
    assert all(s.page_number is None for s in result.sections)


def test_docx_merged_cells_are_not_repeated(tmp_path):
    document = docx.Document()
    table = document.add_table(rows=1, cols=3)
    merged = table.rows[0].cells[0].merge(table.rows[0].cells[1])
    merged.text = "Merged"
    table.rows[0].cells[2].text = "Other"
    buffer = io.BytesIO()
    document.save(buffer)
    result = extract_text(write(tmp_path, "m.docx", buffer.getvalue()), "docx")
    assert result.sections[0].text == "Merged | Other"


def test_empty_docx_raises(tmp_path):
    buffer = io.BytesIO()
    docx.Document().save(buffer)
    with pytest.raises(ExtractionError, match="No extractable text"):
        extract_text(write(tmp_path, "empty.docx", buffer.getvalue()), "docx")


# --- PPTX -----------------------------------------------------------------------------

def test_pptx_one_section_per_slide_with_titles(tmp_path):
    content = make_pptx([("Q3 Results", "Revenue grew 12%\nCosts fell 3%"), ("Next Steps", "Hire two engineers")])
    result = extract_text(write(tmp_path, "deck.pptx", content), "pptx")
    assert result.page_count == 2
    assert [(s.page_number, s.section_title) for s in result.sections] == [(1, "Q3 Results"), (2, "Next Steps")]
    assert "Revenue grew 12%\nCosts fell 3%" in result.sections[0].text  # bullets stay on separate lines


def test_pptx_includes_notes_tables_and_grouped_shapes(tmp_path):
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])  # title only
    slide.shapes.title.text = "Details"
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(1), Inches(2), Inches(3), Inches(1)).text_frame.text = "Inside a group"
    table = slide.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
    table.cell(0, 0).text, table.cell(0, 1).text = "Region", "Sales"
    table.cell(1, 0).text, table.cell(1, 1).text = "EMEA", "120"
    slide.notes_slide.notes_text_frame.text = "Mention the EMEA growth."
    buffer = io.BytesIO()
    presentation.save(buffer)

    text = extract_text(write(tmp_path, "d.pptx", buffer.getvalue()), "pptx").sections[0].text
    assert "Inside a group" in text
    assert "Region | Sales\nEMEA | 120" in text
    assert "Notes: Mention the EMEA growth." in text


# --- XLSX -----------------------------------------------------------------------------

def test_xlsx_rows_become_header_value_lines(tmp_path):
    content = make_xlsx([
        ["Leave type", "Days", "Carry over"],
        ["Annual", 25, 5],
        [None, None, None],          # empty row -> skipped
        ["Sick", 10, None],          # blank cell -> omitted, and 10 must not become "10.0"
    ])
    result = extract_text(write(tmp_path, "a.xlsx", content), "xlsx")
    assert result.sections[0].section_title == "Sheet"
    assert result.sections[0].text.split("\n") == [
        "Leave type: Annual; Days: 25; Carry over: 5",
        "Leave type: Sick; Days: 10",
    ]


def test_xlsx_multiple_sheets_dates_and_unnamed_columns(tmp_path):
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "Holidays"
    first.append(["Holiday", "Date"])
    first.append(["New Year", datetime(2026, 1, 1)])
    second = workbook.create_sheet("Empty")  # noqa: F841 — no data, should be skipped
    third = workbook.create_sheet("Notes")
    third.append(["Topic", None])
    third.append(["Parking", "Free after 6pm"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    result = extract_text(write(tmp_path, "h.xlsx", buffer.getvalue()), "xlsx")
    assert result.page_count == 3
    by_sheet = {s.section_title: s.text for s in result.sections}
    assert set(by_sheet) == {"Holidays", "Notes"}
    assert by_sheet["Holidays"] == "Holiday: New Year; Date: 2026-01-01"
    assert by_sheet["Notes"] == "Topic: Parking; Column 2: Free after 6pm"


def test_xlsx_row_limit(tmp_path):
    rows = [["n"]] + [[i] for i in range(50)]
    result = extract_text(write(tmp_path, "big.xlsx", make_xlsx(rows)), "xlsx", max_excel_rows=10)
    assert len(result.sections[0].text.split("\n")) == 10


# --- TXT ------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        (make_txt("Café menu"), "Café menu"),                        # UTF-8
        ("﻿With BOM".encode("utf-8"), "With BOM"),             # BOM stripped
        ("Smart “quotes” €5".encode("cp1252"), "Smart “quotes” €5"),  # Windows-1252
    ],
)
def test_txt_encodings(tmp_path, raw, expected):
    assert extract_text(write(tmp_path, "a.txt", raw), "txt").sections[0].text == expected


def test_whitespace_only_txt_raises(tmp_path):
    with pytest.raises(ExtractionError):
        extract_text(write(tmp_path, "a.txt", b"   \n\n  "), "txt")
