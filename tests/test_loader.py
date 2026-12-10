from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import datasentry
from datasentry.errors import (
    DatasetLoadError,
    DatasetNotFoundError,
    UnsupportedFormatError,
)
from datasentry.io import ImageDataset, TabularDataset, canonical_split, load, read_table


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


@pytest.mark.parametrize(
    "name,expected",
    [("train", "train"), ("churn_train", "train"), ("Training", "train"), ("valid", "validation"),
     ("dev", "validation"), ("test-2024", "test"), ("holdout", "test"), ("contest", None), ("data", None)],
)
def test_canonical_split(name: str, expected: str | None) -> None:
    assert canonical_split(name) == expected


def test_csv(tmp_path: Path, df: pd.DataFrame) -> None:
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    ds = load(p)
    assert isinstance(ds, TabularDataset)
    assert ds.splits["data"].shape == (3, 2)
    assert ds.name == "d"


def test_semicolon_csv_is_sniffed(tmp_path: Path) -> None:
    p = tmp_path / "d.csv"
    p.write_text("a;b\n1;2\n3;4\n")
    assert list(read_table(p).columns) == ["a", "b"]


def test_tsv_and_latin1(tmp_path: Path) -> None:
    p = tmp_path / "d.tsv"
    p.write_bytes("name\tcity\nJosé\tMünchen\n".encode("latin-1"))
    out = read_table(p)
    assert out.iloc[0]["city"] == "München"


def test_excel_and_split_sheets(tmp_path: Path, df: pd.DataFrame) -> None:
    p = tmp_path / "d.xlsx"
    df.to_excel(p, index=False)
    assert load(p).splits["data"].shape == (3, 2)
    p2 = tmp_path / "splits.xlsx"
    with pd.ExcelWriter(p2) as w:
        df.to_excel(w, sheet_name="train", index=False)
        df.to_excel(w, sheet_name="test", index=False)
    ds = load(p2)
    assert ds.is_split and list(ds.splits) == ["train", "test"]


def test_parquet_json_jsonl(tmp_path: Path, df: pd.DataFrame) -> None:
    df.to_parquet(tmp_path / "d.parquet")
    df.to_json(tmp_path / "d.json", orient="records")
    df.to_json(tmp_path / "d.jsonl", orient="records", lines=True)
    for name in ("d.parquet", "d.json", "d.jsonl"):
        assert load(tmp_path / name).splits["data"].shape == (3, 2), name


def test_json_lines_with_json_extension(tmp_path: Path, df: pd.DataFrame) -> None:
    df.to_json(tmp_path / "d.json", orient="records", lines=True)
    assert load(tmp_path / "d.json").splits["data"].shape == (3, 2)


def test_sample_rows(tmp_path: Path) -> None:
    pd.DataFrame({"a": range(100)}).to_csv(tmp_path / "d.csv", index=False)
    assert len(load(tmp_path / "d.csv", sample_rows=10).splits["data"]) == 10


def test_split_folder(split_dir: Path) -> None:
    ds = load(split_dir)
    assert ds.is_split and list(ds.splits) == ["train", "test"]


def test_split_subfolders(tmp_path: Path, df: pd.DataFrame) -> None:
    for s in ("train", "val"):
        (tmp_path / s).mkdir()
        df.to_csv(tmp_path / s / "data.csv", index=False)
    ds = load(tmp_path)
    assert ds.is_split and list(ds.splits) == ["train", "validation"]


def test_unrelated_files_are_not_splits(tmp_path: Path, df: pd.DataFrame) -> None:
    df.to_csv(tmp_path / "users.csv", index=False)
    df.to_csv(tmp_path / "orders.csv", index=False)
    ds = load(tmp_path)
    assert not ds.is_split and set(ds.splits) == {"users", "orders"}
    assert ds.notes


def test_image_folder(image_dir: Path) -> None:
    ds = load(image_dir)
    assert isinstance(ds, ImageDataset)
    assert ds.is_split and len(ds.items) == 40
    assert {i.label for i in ds.items} == {"cat", "dog"}


def test_flat_image_folder(tmp_path: Path) -> None:
    from conftest import make_image

    make_image(tmp_path / "a.png")
    ds = load(tmp_path)
    assert isinstance(ds, ImageDataset) and ds.items[0].label is None


def test_dataframe_and_dict_inputs(df: pd.DataFrame) -> None:
    assert load(df).splits["data"].equals(df)
    ds = load({"Train": df, "Test": df})
    assert ds.is_split and list(ds.splits) == ["train", "test"]
    ds2 = load({"a": df, "b": df})
    assert not ds2.is_split


def test_polars_like_object(df: pd.DataFrame) -> None:
    class FakePolars:
        def to_pandas(self) -> pd.DataFrame:
            return df

    assert load(FakePolars()).splits["data"].shape == (3, 2)
    assert load({"train": FakePolars(), "test": FakePolars()}).is_split


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError):
        load(tmp_path / "missing.csv")
    (tmp_path / "x.docx").write_text("hi")
    with pytest.raises(UnsupportedFormatError):
        load(tmp_path / "x.docx")
    (tmp_path / "empty.csv").write_text("")
    with pytest.raises(DatasetLoadError):
        load(tmp_path / "empty.csv")
    empty_dir = tmp_path / "nothing"
    empty_dir.mkdir()
    with pytest.raises(UnsupportedFormatError):
        load(empty_dir)
    with pytest.raises(UnsupportedFormatError):
        load(42)
    with pytest.raises(UnsupportedFormatError):
        load({"train": [1, 2, 3]})
    with pytest.raises(DatasetLoadError):
        load({})


def test_single_image_is_rejected(tmp_path: Path) -> None:
    from conftest import make_image

    make_image(tmp_path / "a.png")
    with pytest.raises(UnsupportedFormatError, match="single image"):
        load(tmp_path / "a.png")


def test_public_load_alias() -> None:
    assert datasentry.load is load
