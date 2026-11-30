import io

import pytest

from app.core.exceptions import EmptyFileError, FileTooLargeError, UnsupportedFileError
from app.utils.file_validation import (
    get_file_type,
    is_within_directory,
    sanitize_display_filename,
    save_stream_with_limit,
    validate_file_signature,
)
from tests.sample_files import SAMPLES, make_docx, make_pdf, make_zip

MB = 1024 * 1024


# --- Extension ----------------------------------------------------------------

@pytest.mark.parametrize(
    "filename,expected",
    [("a.pdf", "pdf"), ("A.PDF", "pdf"), ("x.docx", "docx"), ("s.pptx", "pptx"),
     ("t.xlsx", "xlsx"), ("notes.txt", "txt"), ("archive.2024.final.pdf", "pdf")],
)
def test_supported_extensions(filename, expected):
    assert get_file_type(filename) == expected


@pytest.mark.parametrize("filename", ["virus.exe", "image.png", "noextension", "", None, "a.pdf.exe"])
def test_unsupported_extensions(filename):
    with pytest.raises(UnsupportedFileError):
        get_file_type(filename)


def test_legacy_office_format_gets_helpful_hint():
    with pytest.raises(UnsupportedFileError, match=r"save the file as \.pptx"):
        get_file_type("slides.ppt")


# --- Size limit + hashing -----------------------------------------------------------

def test_save_stream_copies_and_hashes(tmp_path):
    saved = save_stream_with_limit(io.BytesIO(b"hello"), tmp_path / "f", max_bytes=MB)
    assert saved.size_bytes == 5
    assert (tmp_path / "f").read_bytes() == b"hello"
    # sha256("hello") — a well-known value
    assert saved.sha256 == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_save_stream_rejects_oversized_and_cleans_up(tmp_path):
    with pytest.raises(FileTooLargeError):
        save_stream_with_limit(io.BytesIO(b"x" * (MB + 1)), tmp_path / "f", max_bytes=MB)
    assert not (tmp_path / "f").exists()


def test_save_stream_accepts_exactly_the_limit(tmp_path):
    assert save_stream_with_limit(io.BytesIO(b"x" * MB), tmp_path / "f", max_bytes=MB).size_bytes == MB


def test_save_stream_rejects_empty_file(tmp_path):
    with pytest.raises(EmptyFileError):
        save_stream_with_limit(io.BytesIO(b""), tmp_path / "f", max_bytes=MB)
    assert not (tmp_path / "f").exists()


# --- Content signature -----------------------------------------------------------------

@pytest.mark.parametrize("file_type", list(SAMPLES))
def test_real_files_pass_signature_check(tmp_path, file_type):
    path = tmp_path / f"sample.{file_type}"
    path.write_bytes(SAMPLES[file_type]())
    validate_file_signature(path, file_type, max_uncompressed_bytes=100 * MB)


@pytest.mark.parametrize(
    "content,claimed_type",
    [
        (b"just some text", "pdf"),                    # text renamed to .pdf
        (make_pdf(), "docx"),                          # PDF renamed to .docx
        (make_docx(), "pptx"),                         # DOCX renamed to .pptx (both ZIPs!)
        (make_docx(), "xlsx"),
        (make_zip({"readme.txt": b"hi"}), "docx"),     # plain ZIP renamed to .docx
        (b"PK\x03\x04 truncated garbage", "docx"),     # ZIP magic but not a real archive
        (b"\x89PNG\r\n\x1a\n\x00\x00", "txt"),          # binary image renamed to .txt
        ("UTF-16 text".encode("utf-16"), "txt"),       # UTF-16 contains NUL bytes
    ],
)
def test_mismatched_content_is_rejected(tmp_path, content, claimed_type):
    path = tmp_path / "upload"
    path.write_bytes(content)
    with pytest.raises(UnsupportedFileError):
        validate_file_signature(path, claimed_type, max_uncompressed_bytes=100 * MB)


def test_zip_bomb_is_rejected(tmp_path):
    # 5 MB of zeros compresses to a few KB — a miniature zip bomb.
    content = make_zip({"word/document.xml": b"0" * (5 * MB)})
    path = tmp_path / "bomb.docx"
    path.write_bytes(content)
    assert path.stat().st_size < 100_000
    with pytest.raises(UnsupportedFileError, match="unreasonably large"):
        validate_file_signature(path, "docx", max_uncompressed_bytes=1 * MB)


# --- Filenames ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\Desktop\\report.pdf", "report.pdf"),
        ("bad\x00name\n.pdf", "badname.pdf"),
        ("  spaced    out  .pdf", "spaced out.pdf"),
        ("evil\u202egnp.pdf", "evilgnp.pdf"),   # right-to-left override character removed
        ("café.txt", "café.txt"),                # normal Unicode is kept
        ("", "untitled"),
        ("../", "untitled"),
    ],
)
def test_sanitize_display_filename(raw, expected):
    assert sanitize_display_filename(raw) == expected


def test_long_filenames_are_shortened_keeping_extension():
    name = sanitize_display_filename("a" * 500 + ".pdf")
    assert len(name) == 200
    assert name.endswith(".pdf")


def test_is_within_directory(tmp_path):
    assert is_within_directory(tmp_path / "file.pdf", tmp_path)
    assert not is_within_directory(tmp_path / ".." / "escape.pdf", tmp_path)
