"""Understand file names: natural order, numbered sequences, copies."""

from __future__ import annotations

import re
from dataclasses import dataclass

_LAST_NUMBER = re.compile(r"^(.*?)(\d+)(\D*)$", re.S)
_COPY = re.compile(r"^(?:Copy of (?P<a>.+)|(?P<b>.+?)(?: ?\(\d+\)| - Copy(?: ?\(\d+\))?| copy(?: \d+)?))$", re.I)
_YEAR_FIRST = re.compile(r"(?<!\d)(?:19|20)\d{2}[-_. ]?(?:0[1-9]|1[0-2])(?:[-_. ]?(?:0[1-9]|[12]\d|3[01]))?(?!\d)")
_HASH = re.compile(r"^(?=.*\d)(?=.*[a-f])[0-9a-f-]{12,}$", re.I)
_MAX_DIGITS = 9  # longer numbers are timestamps or IDs, not counters
# Parallel folders whose files are matched by name (images/12.jpg with labels/12.txt).
PAIRED_FOLDERS = {
    "images", "image", "imgs", "img", "labels", "masks", "mask", "annotations", "annotation", "annots",
}


@dataclass(frozen=True)
class NumberedName:
    """'frame_007_left' -> prefix 'frame_', digits '007', suffix '_left'."""

    prefix: str
    digits: str
    suffix: str

    @property
    def number(self) -> int:
        return int(self.digits)


def natural_key(text: str) -> tuple:
    """Sort key that puts img_2 before img_10."""
    parts = re.split(r"(\d+)", text.lower())
    return tuple((0, int(p), "") if p.isdecimal() else (1, 0, p) for p in parts if p), text


def parse_numbered(stem: str) -> NumberedName | None:
    """The counter in a file name, or None for dates, hashes, IDs and names without one."""
    if _HASH.match(stem) or _YEAR_FIRST.search(stem):
        return None
    m = _LAST_NUMBER.match(stem)
    if not m or not m[2].isascii() or len(m[2]) > _MAX_DIGITS:
        return None
    return NumberedName(m[1], m[2], m[3])


def copy_of(stem: str) -> str | None:
    """'photo (1)', 'photo - Copy' and 'Copy of photo' -> 'photo'."""
    m = _COPY.match(stem)
    return (m["a"] or m["b"]) if m else None


def pair_group(folder: str) -> str:
    """The folder with images/, labels/, masks/ ... left out, so paired files share a group."""
    return "/".join(p for p in folder.split("/") if p and p.lower() not in PAIRED_FOLDERS)


def name_shape(stem: str) -> str:
    """The naming pattern, with every number replaced by '#'."""
    return re.sub(r"\d+", "#", stem)


def ranges(numbers: list[int], limit: int = 8) -> str:
    """[4, 5, 6, 9] -> '4-6, 9'."""
    runs: list[list[int]] = []
    for n in sorted(numbers):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs[:limit])
    return text + (f" and {len(runs) - limit} more gaps" if len(runs) > limit else "")
