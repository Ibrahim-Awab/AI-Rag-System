"""Phase 3 — cleaning tests: one test per cleaning rule."""

import pytest

from app.services.extraction_service import ExtractedSection
from app.services.preprocessing_service import clean_text, looks_like_heading, preprocess_sections


def pdf_clean(text: str) -> str:
    return clean_text(text, join_wrapped_lines=True)


def test_readme_example():
    raw = "  Annual   Leave\n\nEmployees are entitled to 25 days of paid\nannual leave per calendar year. Unused days\n(max 5) may be carried over."
    assert pdf_clean(raw) == (
        "Annual Leave\n\nEmployees are entitled to 25 days of paid annual leave per calendar year. "
        "Unused days (max 5) may be carried over."
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ﬁnancial ﬂow", "financial flow"),                 # ligatures
        ("25 days", "25 days"),                         # non-breaking space
        ("１２３", "123"),                                    # full-width digits
        ("zero​width", "zerowidth"),                    # zero-width space
        ("soft­hyphen", "softhyphen"),                  # soft hyphen
        ("bell\x07 and nul\x00", "bell and nul"),            # control characters
        ("bad � decode", "bad decode"),                 # replacement character
        ("windows\r\nline\rendings", "windows\nline\nendings"),
        ("tabs\tand    spaces", "tabs and spaces"),
        ("  trimmed  \n  lines  ", "trimmed\nlines"),
        ("para one\n\n\n\n\npara two", "para one\n\npara two"),
    ],
)
def test_cleaning_rules(raw, expected):
    assert clean_text(raw) == expected


def test_hyphenated_line_break_is_rejoined_only_for_wrapped_text():
    assert pdf_clean("the employ-\nees are") == "the employees are"
    assert clean_text("the employ-\nees are") == "the employ-\nees are"  # DOCX/PPTX: untouched


def test_capitalised_hyphenation_is_not_joined():
    assert pdf_clean("COVID-\n19 rules") == "COVID-\n19 rules"


def test_list_items_keep_their_line_breaks():
    raw = "Benefits include the following\n- Health insurance\n- Pension plan\n1. Apply online\n2) Wait"
    assert pdf_clean(raw) == raw


def test_headings_keep_their_line_break():
    assert pdf_clean("Sick Leave Policy\nEmployees must call in.") == "Sick Leave Policy\nEmployees must call in."


def test_paragraph_breaks_are_preserved():
    raw = "First paragraph line one\nline two.\n\nSecond paragraph."
    assert pdf_clean(raw) == "First paragraph line one line two.\n\nSecond paragraph."


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Annual Leave", True),
        ("TERMS AND CONDITIONS", True),
        ("Rules of the Road", True),                       # minor words may be lowercase
        ("Employees are entitled to 25 days of paid", False),
        ("Annual Leave.", False),                          # ends like a sentence
        ("", False),
        ("2026", False),
    ],
)
def test_looks_like_heading(line, expected):
    assert looks_like_heading(line) is expected


def test_preprocess_drops_empty_sections_and_keeps_metadata():
    sections = [
        ExtractedSection(text="  Page   one  ", page_number=1),
        ExtractedSection(text=" \n​\n ", page_number=2),   # only invisible characters
        ExtractedSection(text="Page three", page_number=3, section_title="  Intro  "),
    ]
    cleaned = preprocess_sections(sections, "pdf")
    assert [(s.page_number, s.text, s.section_title) for s in cleaned] == [
        (1, "Page one", None),
        (3, "Page three", "Intro"),
    ]


def test_bullets_in_pptx_are_not_joined():
    sections = [ExtractedSection(text="Reduce costs\nImprove quality", page_number=1)]
    assert preprocess_sections(sections, "pptx")[0].text == "Reduce costs\nImprove quality"


def test_xlsx_rows_are_not_joined():
    sections = [ExtractedSection(text="Type: Annual; Days: 25\nType: Sick; Days: 10")]
    assert preprocess_sections(sections, "xlsx")[0].text == "Type: Annual; Days: 25\nType: Sick; Days: 10"
