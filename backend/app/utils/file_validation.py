"""
Upload validation (Phase 1).

An uploaded file is untrusted input. We check it in layers, cheapest first:

1. Extension      — is the file type one we support at all?
2. Size           — counted while copying, so a huge upload is cut off early.
3. Content        — do the first bytes / internal structure really match the
                    extension? (The browser's MIME type and the filename are
                    both chosen by the client and can be faked.)
4. Filename       — the user's filename is only ever used as display text;
                    the file on disk gets a server-generated name.

Everything here is a plain function so it can be unit-tested without HTTP.
"""

import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.core.exceptions import EmptyFileError, FileTooLargeError, UnsupportedFileError

# Extension -> internal file type.
SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".txt": "txt",
}

# Old binary Office formats get a specific hint instead of a generic error.
_LEGACY_FORMAT_HINTS = {
    ".doc": ".docx",
    ".ppt": ".pptx",
    ".xls": ".xlsx",
}

# DOCX, PPTX and XLSX are ZIP archives ("Office Open XML"). Each must contain
# this file, which identifies what kind of document the archive is.
_OOXML_REQUIRED_MEMBER = {
    "docx": "word/document.xml",
    "pptx": "ppt/presentation.xml",
    "xlsx": "xl/workbook.xml",
}

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"

# Copy uploads in 1 MB blocks: constant memory use regardless of file size.
_COPY_BLOCK_SIZE = 1024 * 1024
MAX_FILENAME_LENGTH = 200


# --- 1. Extension -------------------------------------------------------------

def get_file_type(filename: str | None) -> str:
    """Map a filename to our internal file type, or raise UnsupportedFileError."""
    if not filename:
        raise UnsupportedFileError("The upload has no filename.")
    extension = Path(filename).suffix.lower()  # ".PDF" and ".pdf" are the same type
    if extension in SUPPORTED_EXTENSIONS:
        return SUPPORTED_EXTENSIONS[extension]
    if extension in _LEGACY_FORMAT_HINTS:
        raise UnsupportedFileError(
            f"{extension} files aren't supported. "
            f"Please save the file as {_LEGACY_FORMAT_HINTS[extension]} and upload it again."
        )
    shown = extension or "Files without an extension"
    raise UnsupportedFileError(
        f"{shown} is not supported. Supported types: PDF, DOCX, PPTX, XLSX, TXT."
    )


# --- 2. Size (+ hash) while copying ---------------------------------------------

@dataclass
class SavedUpload:
    path: Path
    size_bytes: int
    sha256: str  # fingerprint of the content, used for duplicate detection


def save_stream_with_limit(source: BinaryIO, destination: Path, max_bytes: int) -> SavedUpload:
    """
    Copy `source` to `destination` block by block, enforcing `max_bytes`.

    While copying we also feed every block into a SHA-256 hash, so we get the
    file's fingerprint without reading it a second time.

    On any failure the partially written file is deleted.
    """
    hasher = hashlib.sha256()
    total = 0
    try:
        with destination.open("wb") as out:
            while block := source.read(_COPY_BLOCK_SIZE):
                total += len(block)
                if total > max_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the {max_bytes // (1024 * 1024)} MB limit."
                    )
                hasher.update(block)
                out.write(block)
        if total == 0:
            raise EmptyFileError()
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return SavedUpload(path=destination, size_bytes=total, sha256=hasher.hexdigest())


# --- 3. Content (magic bytes / structure) ------------------------------------------

def validate_file_signature(path: Path, file_type: str, max_uncompressed_bytes: int) -> None:
    """
    Check that the file's actual content matches its claimed type.

    `max_uncompressed_bytes` protects against "zip bombs": tiny ZIP files that
    expand to gigabytes when a parser opens them.
    """
    with path.open("rb") as f:
        header = f.read(8)

    mismatch = UnsupportedFileError(f"The file content does not match its .{file_type} extension.")

    if file_type == "pdf":
        if not header.startswith(_PDF_MAGIC):
            raise mismatch
        return

    if file_type in _OOXML_REQUIRED_MEMBER:
        if not header.startswith(_ZIP_MAGIC) or not zipfile.is_zipfile(path):
            raise mismatch
        try:
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
                # The archive's directory lists each member's uncompressed size,
                # so we can check the total without extracting anything.
                uncompressed = sum(info.file_size for info in archive.infolist())
        except zipfile.BadZipFile as exc:
            raise mismatch from exc
        if _OOXML_REQUIRED_MEMBER[file_type] not in names:
            raise mismatch
        if uncompressed > max_uncompressed_bytes:
            raise UnsupportedFileError("The document expands to an unreasonably large size.")
        return

    if file_type == "txt":
        # Binary files (images, executables, UTF-16 text) contain NUL bytes;
        # normal UTF-8 / Windows-1252 / Latin-1 text never does.
        with path.open("rb") as f:
            while block := f.read(_COPY_BLOCK_SIZE):
                if b"\x00" in block:
                    raise UnsupportedFileError(
                        "This .txt file looks binary. Please upload plain text (UTF-8)."
                    )
        return

    raise UnsupportedFileError(f"Unknown file type: {file_type}")


# --- 4. Filenames --------------------------------------------------------------

def sanitize_display_filename(filename: str) -> str:
    """
    Turn a client-supplied filename into safe display text.

    This name is NEVER used to build a filesystem path — files are stored as
    `{document_id}{ext}`. We still clean it because it is shown in the UI,
    written to logs and sent to the LLM as a source label.

        "../../etc/passwd.txt"      -> "passwd.txt"
        "C:\\Users\\me\\report.pdf"   -> "report.pdf"
        "bad\\x00name\\n.pdf"         -> "badname.pdf"
    """
    # Treat both "/" and "\" as separators and keep only the last part.
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    # NFC normalisation: "é" typed as e + accent becomes one character.
    name = unicodedata.normalize("NFC", name)
    # Drop control and other invisible "C*" category characters (NUL, newline, RTL override...).
    name = "".join(ch for ch in name if not unicodedata.category(ch).startswith("C"))
    name = re.sub(r"\s+", " ", name).strip(" .")

    suffix = Path(name).suffix
    stem = name[: -len(suffix)] if suffix else name
    if not stem:
        stem = "untitled"
    # Shorten long names but keep the extension visible.
    max_stem = MAX_FILENAME_LENGTH - len(suffix)
    return stem[:max_stem].rstrip() + suffix


def is_within_directory(path: Path, directory: Path) -> bool:
    """Defence in depth: confirm a resolved path stays inside `directory`."""
    return path.resolve().is_relative_to(directory.resolve())
