"""Recognise a file's real format from its first bytes, whatever its name says."""

from __future__ import annotations

from pathlib import Path

HEAD_BYTES = 4096

# Formats with a fixed signature at the start of the file.
_MAGIC: list[tuple[bytes, str]] = [
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF87a", "GIF image"),
    (b"GIF89a", "GIF image"),
    (b"II*\x00", "TIFF image"),
    (b"MM\x00*", "TIFF image"),
    (b"%PDF", "PDF document"),
    (b"PK\x03\x04", "zip archive"),
    (b"PK\x05\x06", "zip archive"),
    (b"\x1f\x8b", "gzip archive"),
    (b"7z\xbc\xaf\x27\x1c", "7z archive"),
    (b"Rar!\x1a\x07", "RAR archive"),
    (b"PAR1", "Parquet file"),
    (b"ARROW1", "Feather file"),
    (b"\x93NUMPY", "NumPy array"),
    (b"\x89HDF\r\n\x1a\n", "HDF5 file"),
    (b"MATLAB 5.0 MAT-file", "MATLAB file"),
    (b"MATLAB 7.3 MAT-file", "MATLAB file"),
    (b"fLaC", "FLAC audio"),
    (b"OggS", "Ogg audio"),
    (b"ID3", "MP3 audio"),
    (b"SQLite format 3\x00", "SQLite database"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "old Office file"),
]

# What a file with this extension must contain. Only formats with a reliable signature.
EXPECTED: dict[str, set[str]] = {
    ".png": {"PNG image"},
    ".jpg": {"JPEG image"},
    ".jpeg": {"JPEG image"},
    ".gif": {"GIF image"},
    ".webp": {"WebP image"},
    ".tif": {"TIFF image"},
    ".tiff": {"TIFF image"},
    ".pdf": {"PDF document"},
    ".zip": {"zip archive"},
    ".npz": {"zip archive"},
    ".xlsx": {"zip archive"},
    ".xlsm": {"zip archive"},
    ".docx": {"zip archive"},
    ".xls": {"old Office file"},
    ".gz": {"gzip archive"},
    ".parquet": {"Parquet file"},
    ".pq": {"Parquet file"},
    ".feather": {"Feather file"},
    ".npy": {"NumPy array"},
    ".h5": {"HDF5 file"},
    ".hdf5": {"HDF5 file"},
    ".wav": {"WAV audio"},
    ".flac": {"FLAC audio"},
    ".ogg": {"Ogg audio"},
    ".db": {"SQLite database"},
    ".sqlite": {"SQLite database"},
    ".sqlite3": {"SQLite database"},
}
# MATLAB v4 files have no header, and BMP/MP3 signatures are too short to trust on their own,
# so these only count as wrong when they hold another recognised format.
LOOSE: set[str] = {".mat", ".bmp", ".mp3"}
TEXT_EXTENSIONS = {".csv", ".tsv", ".tab", ".txt", ".json", ".jsonl", ".ndjson", ".xml", ".yaml", ".yml"}


def read_head(path: Path) -> bytes:
    with path.open("rb") as fh:
        return fh.read(HEAD_BYTES)


def _is_html(head: bytes) -> bool:
    start = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return start.startswith((b"<!doctype html", b"<html", b"<head", b"<?xml version")) and (
        b"<html" in start or b"<!doctype html" in start
    )


def detect(head: bytes) -> str | None:
    """The format the bytes start with, 'HTML page', 'text', or None when unknown."""
    for magic, kind in _MAGIC:
        if head.startswith(magic):
            return kind
    if head[:4] == b"RIFF" and head[8:12] in (b"WAVE", b"WEBP"):
        return "WAV audio" if head[8:12] == b"WAVE" else "WebP image"
    if _is_html(head):
        return "HTML page"
    if head and is_text(head):
        return "text"
    return None


def is_text(head: bytes) -> bool:
    """True for UTF-8 or Latin-1 style text: no NUL bytes and few control characters."""
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 text has NULs between characters
        return True
    if b"\x00" in head:
        return False
    control = sum(1 for b in head if b < 32 and b not in (9, 10, 12, 13, 27))
    return control <= len(head) * 0.01


WEB_EXTENSIONS = {".html", ".htm", ".xhtml", ".shtml", ".svg", ".php", ".asp", ".aspx", ".jsp", ".md", ".rst",
                  ".eml", ".mhtml", ".vue", ".hbs", ".j2", ".jinja", ".tmpl", ".template"}


def problem(extension: str, head: bytes) -> tuple[str, str] | None:
    """(what is wrong, what the file holds) when the content does not fit the extension."""
    if not head:
        return None
    found = detect(head)
    expected = EXPECTED.get(extension)
    if expected:
        if found in expected:
            return None
        if found is None:
            return ("does not start like " + _article(next(iter(expected))), "unknown data")
        return (f"contains {_article(found)}", found)
    if extension in LOOSE:
        if found in (None, "text") or (extension == ".bmp" and head.startswith(b"BM")) or (
            extension == ".mp3" and found == "MP3 audio") or (extension == ".mat" and found == "MATLAB file"):
            return None
        return (f"contains {_article(found)}", found)
    if extension in TEXT_EXTENSIONS:
        if found == "HTML page" and extension not in (".xml",):
            return ("contains an HTML page", found)
        if found not in (None, "text"):
            return (f"contains {_article(found)}", found)
        if found is None:
            return ("contains binary data, not text", "binary data")
        return None
    # Any other data file holding a web page is almost always a failed download (an error or login page).
    if found == "HTML page" and extension not in WEB_EXTENSIONS:
        return ("contains an HTML page", found)
    return None


def _article(kind: str) -> str:
    vowel_sound = kind[0].lower() in "aeiou" or kind.startswith(("HTML", "HDF", "MP3", "SQL"))
    return ("an " if vowel_sound else "a ") + kind
