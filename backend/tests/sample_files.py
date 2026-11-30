"""
Generate small, real sample documents in memory for tests.

Creating them with the same libraries we parse them with (instead of checking
binary files into git) keeps fixtures tiny, readable and easy to change.
"""

import io
import zipfile

import docx
import openpyxl
import pptx
import pymupdf


def make_pdf(pages: list[str] | None = None) -> bytes:
    document = pymupdf.open()
    for text in pages or ["Hello from a PDF. This page has a real text layer."]:
        page = document.new_page()
        page.insert_text((72, 72), text)
    return document.tobytes()


def make_docx(paragraphs: list[str] | None = None) -> bytes:
    document = docx.Document()
    for text in paragraphs or ["Hello from a DOCX."]:
        document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_pptx(slides: list[tuple[str, str]] | None = None) -> bytes:
    presentation = pptx.Presentation()
    for title, body in slides or [("Hello", "Hello from a PPTX.")]:
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])  # title + content
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def make_xlsx(rows: list[list] | None = None) -> bytes:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    for row in rows or [["Name", "Days"], ["Annual leave", 25]]:
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def make_txt(text: str = "Hello from a text file.") -> bytes:
    return text.encode("utf-8")


def make_zip(members: dict[str, bytes]) -> bytes:
    """A ZIP that is NOT a valid Office document (for mismatch tests)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


SAMPLES = {
    "pdf": make_pdf,
    "docx": make_docx,
    "pptx": make_pptx,
    "xlsx": make_xlsx,
    "txt": make_txt,
}
