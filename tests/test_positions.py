"""Row examples point at the right line or sheet row of the source file.

pandas numbers rows 0, 1, 2, ... but blank lines, a header and values that span several
lines mean ``index + 2`` is often not the line in the file. These tests pin the cases a
tester found (a blank line between records) and the ones that break the same way.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

import datasentry
from datasentry import demo
from datasentry.io.positions import SourceFile, csv_record_lines, row_positions
from datasentry.models import Report
from datasentry.reports.text import report_text


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The demo datasets, the same files `datasentry demo` writes."""
    return demo.generate(tmp_path_factory.mktemp("samples") / "demo", quiet=True)


CASES = {
    # name: (file content, expected start line of each data record)
    "plain": ("a,b\n1,x\n2,y\n", [2, 3]),
    "blank line between records": ("a,b\n1,x\n\n2,y\n", [2, 4]),
    "several blank lines": ("a,b\n1,x\n\n\n\n2,y\n", [2, 6]),
    "whitespace-only line": ("a,b\n1,x\n   \n2,y\n", [2, 4]),
    "tab-only line": ("a,b\n1,x\n\t\n2,y\n", [2, 4]),
    "line of bare commas is a row": ("a,b\n1,x\n,\n2,y\n", [2, 3, 4]),
    "blank lines before the header": ("\n\na,b\n1,x\n2,y\n", [4, 5]),
    "quoted value over two lines": ('a,b\n1,"line one\nline two"\n2,y\n', [2, 4]),
    "quoted value with a blank line inside": ('a,b\n1,"x\n\ny"\n2,y\n', [2, 5]),
    "windows line endings": ("a,b\r\n1,x\r\n\r\n2,y\r\n", [2, 4]),
    "no newline at the end": ("a,b\n1,x\n2,y", [2, 3]),
    "quoted comma": ('a,b\n1,"x, still x"\n\n2,y\n', [2, 4]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_csv_record_lines_match_the_file_and_pandas(tmp_path: Path, name: str) -> None:
    text, expected = CASES[name]
    path = tmp_path / "data.csv"
    path.write_bytes(text.encode())
    lines = csv_record_lines(path)
    assert lines == expected
    # Same number of records as pandas loads, so position i belongs to pandas row i.
    assert len(lines) == len(pd.read_csv(io.StringIO(text), low_memory=False))


@pytest.mark.parametrize("name", list(CASES))
def test_record_starts_on_the_line_holding_its_first_value(tmp_path: Path, name: str) -> None:
    text, _ = CASES[name]
    path = tmp_path / "data.csv"
    path.write_bytes(text.encode())
    physical = path.read_bytes().decode().splitlines()
    df = pd.read_csv(path, low_memory=False)
    for row, line in enumerate(csv_record_lines(path)):
        first = df.iloc[row, 0]
        if pd.notna(first):
            assert physical[line - 1].startswith(str(int(first))), (row, line)


def test_semicolon_and_latin1_files_are_located(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes("name;city\nJosé;Málaga\n\nAna;Köln\n".encode("latin-1"))
    report = datasentry.inspect(path)
    assert report.splits[0].rows == 2
    lines = csv_record_lines(path, ";", "latin-1")
    assert lines == [2, 4]


def test_a_count_mismatch_gives_no_positions(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,x\n2,y\n")
    assert row_positions(SourceFile(path, "csv"), 5) is None  # pandas read 5 rows? then we don't know
    assert row_positions(SourceFile(path, "csv"), 2) == [2, 3]
    assert row_positions(SourceFile(path, "csv", sampled=True), 1) == [2]
    assert row_positions(SourceFile(tmp_path / "gone.csv", "csv"), 2) is None


def test_excel_rows_follow_pandas(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "data.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["a", "b"])
    ws.append([1, "x"])
    ws.append([None, None])  # an empty row in the middle stays a row in pandas
    ws.append([2, "y"])
    ws.append([None, None])  # trailing empty rows are dropped by pandas
    wb.save(path)
    df = pd.read_excel(path)
    positions = row_positions(SourceFile(path, "excel"), len(df))
    assert positions == [2, 3, 4]
    assert df.iloc[2, 0] == 2 and ws.cell(row=positions[2], column=1).value == 2


def _write_splits(root: Path) -> None:
    """Train and test where test has blank lines, a multi-line value and copies of train rows."""
    root.mkdir()
    train = ["id,note,amount,label"] + [f"{i},note {i},{i * 10},{i % 2}" for i in range(1, 41)]
    (root / "train.csv").write_text("\n".join(train) + "\n")
    test = [
        "id,note,amount,label",
        "101,fresh,5,0",
        "",
        '102,"spans',
        'two lines",6,1',
        "",
        "",
        "7,note 7,70,1",  # copy of a train row
        "103,fresh,8,0",
        "9,note 9,90,1",  # copy of a train row
    ]
    (root / "test.csv").write_text("\n".join(test) + "\n")


def test_overlap_examples_name_the_real_line(tmp_path: Path) -> None:
    _write_splits(tmp_path / "data")
    report = datasentry.inspect(tmp_path / "data")
    overlap = next(i for i in report.issues if i.code == "leakage.split_overlap")
    assert overlap.examples == [2, 4]
    assert overlap.example_locations == ["line 8 of test.csv", "line 10 of test.csv"]
    assert overlap.example_labels() == ["index 2 (line 8 of test.csv)", "index 4 (line 10 of test.csv)"]
    lines = (tmp_path / "data" / "test.csv").read_text().splitlines()
    assert lines[8 - 1].startswith("7,") and lines[10 - 1].startswith("9,")


def test_dataframes_keep_just_the_index() -> None:
    train = pd.DataFrame({"a": range(30), "b": [f"v{i}" for i in range(30)]})
    test = train.iloc[[3, 4]].copy()
    report = datasentry.inspect({"train": train, "test": test})
    overlap = next(i for i in report.issues if i.code == "leakage.split_overlap")
    assert overlap.examples_are_rows
    assert overlap.example_locations == []
    assert overlap.example_labels() == ["index 3", "index 4"]


def test_duplicate_examples_in_a_single_file(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    rows = ["a,b"] + [f"{i},v{i}" for i in range(20)] + ["", "5,v5", "6,v6"]
    path.write_text("\n".join(rows) + "\n")
    report = datasentry.inspect(path)
    dupes = next(i for i in report.issues if i.code == "duplicates.rows")
    assert dupes.example_labels() == ["index 20 (line 23 of data.csv)", "index 21 (line 24 of data.csv)"]


def test_value_examples_are_not_labelled_as_rows(samples: Path) -> None:
    report = datasentry.inspect(samples / "customers.csv")
    for issue in report.issues:
        if not issue.examples_are_rows:
            assert issue.example_locations == []
            assert not any(label.startswith("index ") for label in issue.example_labels())


def test_summary_separates_duplicates_from_leakage(tmp_path: Path, samples: Path) -> None:
    _write_splits(tmp_path / "data")
    report = datasentry.inspect(tmp_path / "data")
    assert report.duplicate_rows_within_splits == 0
    assert report.rows_shared_across_splits == 2
    html = report.to_html(offline=True)
    assert "Duplicates within splits" in html and "Rows also in another split" in html
    assert "index 2 (line 8 of test.csv)" in html
    assert "2 rows also in another split" in report_text(report)
    assert "2 rows also appear in another split" in report.to_markdown()

    single = datasentry.inspect(samples / "customers.csv")
    assert single.rows_shared_across_splits is None
    assert "Rows also in another split" not in single.to_html(offline=True)

    unchecked = datasentry.inspect(tmp_path / "data", disable=["split_leakage"])
    assert unchecked.rows_shared_across_splits is None
    assert "not checked" in unchecked.to_html(offline=True)


def test_locations_survive_a_json_round_trip(tmp_path: Path) -> None:
    _write_splits(tmp_path / "data")
    report = datasentry.inspect(tmp_path / "data")
    again = Report.model_validate_json(report.model_dump_json())
    overlap = next(i for i in again.issues if i.code == "leakage.split_overlap")
    assert overlap.example_labels() == ["index 2 (line 8 of test.csv)", "index 4 (line 10 of test.csv)"]


def test_loans_sample_matches_what_the_tester_saw(samples: Path) -> None:
    report = datasentry.inspect(samples / "loans")
    overlap = next(i for i in report.issues if i.code == "leakage.split_overlap")
    assert overlap.affected_rows == 87
    assert overlap.example_labels()[0] == "index 600 (line 602 of test.csv)"
    assert report.rows_shared_across_splits == 87


def test_split_workbook_names_the_sheet(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "data.xlsx"
    wb = openpyxl.Workbook()
    train = wb.active
    train.title = "train"
    train.append(["id", "amount", "label"])
    for i in range(1, 31):
        train.append([i, i * 10, i % 2])
    test = wb.create_sheet("test")
    test.append(["id", "amount", "label"])
    test.append([100, 5, 0])
    test.append([101, 6, 1])
    test.append([7, 70, 1])  # copy of a train row
    wb.save(path)
    report = datasentry.inspect(path)
    overlap = next(i for i in report.issues if i.code == "leakage.split_overlap")
    assert overlap.example_labels() == ["index 2 (row 4 of sheet 'test')"]
