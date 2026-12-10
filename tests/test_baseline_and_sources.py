from __future__ import annotations

import sqlite3
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import codes

import datasentry
from datasentry.baseline import Baseline, check_baseline, create_baseline
from datasentry.errors import ConfigError, DataSentryError, DatasetLoadError, DatasetNotFoundError


# ----------------------------------------------------------------------------- baselines
def test_baseline_self_check_is_clean(clean_df: pd.DataFrame, tmp_path: Path) -> None:
    b = create_baseline(clean_df, target="label")
    assert b.target == "label" and b.column("x1").family == "number"
    path = b.save(tmp_path / "b.json")
    assert Baseline.load(path).columns == b.columns
    r = datasentry.inspect(clean_df, target="label", baseline=path)
    assert not [i for i in r.issues if i.detector == "contract"]
    assert "contract" in r.detectors_run


def test_baseline_catches_contract_violations(clean_df: pd.DataFrame, rng: np.random.Generator) -> None:
    b = create_baseline(clean_df)
    new = clean_df.drop(columns=["count"]).assign(extra=1)
    new["x1"] = new["x1"] * 100  # unit change
    new["x2"] = new["x2"].astype(str)  # type change
    new.loc[:5, "color"] = "purple"  # unseen category
    new.loc[: len(new) // 2, "label"] = None  # missing values
    issues = check_baseline(new, b)
    got = {i.code for i in issues}
    assert {"contract.missing_column", "contract.new_column", "contract.type_changed",
            "contract.out_of_range", "contract.unseen_categories", "contract.missing_increase",
            "contract.drift"} <= got
    assert next(i for i in issues if i.code == "contract.missing_column").severity.value == "critical"


def test_baseline_accepts_object_and_dict(clean_df: pd.DataFrame) -> None:
    b = create_baseline(clean_df)
    assert datasentry.inspect(clean_df, baseline=b).score == datasentry.inspect(
        clean_df, baseline=b.model_dump()).score


def test_baseline_errors(tmp_path: Path, image_dir: Path) -> None:
    with pytest.raises(DatasetNotFoundError):
        Baseline.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ConfigError):
        Baseline.load(bad)
    with pytest.raises(ConfigError):
        create_baseline(image_dir)


# ----------------------------------------------------------------------------- sources
def test_sqlite_sources(tmp_path: Path, clean_df: pd.DataFrame, split_dir: Path) -> None:
    db = tmp_path / "shop.db"
    with sqlite3.connect(db) as conn:
        clean_df.to_sql("orders", conn, index=False)
        clean_df.to_sql("customers", conn, index=False)
    r = datasentry.inspect(f"{db}::orders", target="label")
    assert r.rows == len(clean_df) and r.source.endswith("::orders")
    with pytest.raises(DatasetLoadError, match="2 tables"):
        datasentry.inspect(db)
    with pytest.raises(DatasetLoadError, match="not found"):
        datasentry.inspect(f"{db}::nope")

    splits = tmp_path / "splits.sqlite"
    with sqlite3.connect(splits) as conn:
        pd.read_csv(split_dir / "train.csv").to_sql("train", conn, index=False)
        pd.read_csv(split_dir / "test.csv").to_sql("test", conn, index=False)
    r = datasentry.inspect(splits, sample_rows=50)
    assert [s.name for s in r.splits] == ["train", "test"]


def test_url_source(tmp_path: Path, clean_df: pd.DataFrame) -> None:
    clean_df.to_csv(tmp_path / "data.csv", index=False)
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *a, **k: None  # type: ignore[method-assign]
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/data.csv"
        r = datasentry.inspect(url, target="label")
        assert r.source == url and r.rows == len(clean_df)
        with pytest.raises(DataSentryError):
            datasentry.inspect(f"http://127.0.0.1:{server.server_port}/missing.csv")
    finally:
        server.shutdown()


def test_database_url_needs_table() -> None:
    with pytest.raises(DatasetLoadError, match="table"):
        datasentry.load("postgresql://user@localhost/db")


def test_dataset_dict_like(clean_df: pd.DataFrame) -> None:
    class Split:
        def __init__(self, df: pd.DataFrame) -> None:
            self.df = df

        def to_pandas(self) -> pd.DataFrame:
            return self.df

    class DatasetDict(dict):
        pass

    dd = DatasetDict(train=Split(clean_df), test=Split(clean_df.head(50)))
    ds = datasentry.load(dd)
    assert ds.is_split and set(ds.splits) == {"train", "test"}
    assert "leakage.split_overlap" in codes(datasentry.inspect(dd, target="label"))
