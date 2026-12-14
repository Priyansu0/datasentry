"""Where each loaded row lives in its source file, so findings can point at it.

pandas numbers rows 0, 1, 2, ... in the order it reads them, but that number is
not a line in the file: the header takes a line, blank lines are skipped and a
quoted value can span several lines. The functions here re-read the file and
return, for every row pandas loaded, the line (CSV) or sheet row (Excel) it
started on.

They follow pandas' rules for the options DataSentry uses, and the caller only
trusts the result when it has exactly as many entries as the DataFrame has rows
(or at least as many when only the first rows were read). Anything else returns
``None`` and the report shows the plain index rather than a wrong position.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceFile:
    """The file a split was read from, and how it was read."""

    path: Path
    fmt: str  # "csv" or "excel"
    sep: str = ","
    encoding: str = "utf-8"
    sheet: str | int = 0
    sampled: bool = False

    @property
    def unit(self) -> str:
        return "line" if self.fmt == "csv" else "row"

    def describe(self, position: int) -> str:
        if self.fmt == "csv":
            return f"line {position:,} of {self.path.name}"
        sheet = f"sheet '{self.sheet}'" if isinstance(self.sheet, str) else self.path.name
        return f"row {position:,} of {sheet}"


def _blank(record: list[str]) -> bool:
    """pandas (skip_blank_lines=True) drops empty and whitespace-only lines.

    A line of bare delimiters such as ``,,`` is kept as a row of missing values.
    """
    return not record or (len(record) == 1 and not record[0].strip())


def csv_record_lines(path: Path, sep: str = ",", encoding: str = "utf-8") -> list[int]:
    """1-based line on which each data record starts (the header is excluded)."""
    starts: list[int] = []
    header_seen = False
    with path.open("r", encoding=encoding, errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=sep)
        previous_end = 0
        for record in reader:
            start = previous_end + 1
            previous_end = reader.line_num
            if _blank(record):
                continue
            if not header_seen:
                header_seen = True
                continue
            starts.append(start)
    return starts


def excel_row_count(path: Path, sheet: str | int = 0) -> int | None:
    """Number of data rows pandas reads from a sheet, using openpyxl.

    pandas takes sheet row 1 as the header and keeps empty rows in the middle as
    missing values, dropping only trailing empty rows, so data row ``i`` is sheet
    row ``i + 2``. This returns the count that rule implies, to check it.
    """
    try:
        import openpyxl
    except ImportError:
        return None
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[sheet] if isinstance(sheet, str) else wb.worksheets[sheet]
        last = 0
        for number, values in enumerate(ws.iter_rows(values_only=True), start=1):
            if any(v is not None and v != "" for v in values):
                last = number
        return max(0, last - 1)
    finally:
        wb.close()


def row_positions(source: SourceFile, n_rows: int) -> list[int] | None:
    """Position of each of the first ``n_rows`` rows, or None if it cannot be trusted."""
    try:
        if source.fmt == "csv":
            positions = csv_record_lines(source.path, source.sep, source.encoding)
        elif source.fmt == "excel" and source.path.suffix.lower() in (".xlsx", ".xlsm"):
            count = excel_row_count(source.path, source.sheet)
            positions = None if count is None else [i + 2 for i in range(count)]
        else:
            return None
    except (OSError, csv.Error, ValueError, KeyError, IndexError):
        return None
    if positions is None:
        return None
    if len(positions) == n_rows or (source.sampled and len(positions) > n_rows):
        return positions[:n_rows]
    return None
