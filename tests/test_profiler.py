from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from datasentry.core.profiler import infer_kind, looks_like_id_name, profile_column, profile_split


@pytest.mark.parametrize(
    "values,name,kind",
    [
        ([1.5, 2.5, 3.5, 4.5] * 10, "x", "numeric"),
        ([0, 1, 1, 0] * 10, "flag", "boolean"),
        (["yes", "no"] * 10, "flag", "boolean"),
        ([True, False] * 10, "b", "boolean"),
        (["a", "b", "c"] * 10, "cat", "categorical"),
        (list(range(100)), "user_id", "id"),
        ([f"u{i:04d}" for i in range(50)], "code", "id"),
        (["2024-01-0" + str(i % 9 + 1) for i in range(30)], "when", "datetime"),
        ([" ".join(["lorem ipsum dolor sit amet"] * 3) + str(i) for i in range(40)], "body", "text"),
        ([None, None], "e", "empty"),
    ],
)
def test_infer_kind(values: list, name: str, kind: str) -> None:
    assert infer_kind(pd.Series(values), name) == kind


def test_datetime_dtype() -> None:
    assert infer_kind(pd.Series(pd.date_range("2024", periods=5))) == "datetime"


def test_id_name_heuristics() -> None:
    assert looks_like_id_name("customer_id")
    assert looks_like_id_name("userId")
    assert looks_like_id_name("CustomerID")
    assert looks_like_id_name("Unnamed: 0")
    assert not looks_like_id_name("paid")
    assert not looks_like_id_name("valid")
    assert not looks_like_id_name("")


def test_numeric_profile() -> None:
    p = profile_column(pd.Series([1.0, 2.0, 3.0, np.nan, 0.0, -1.0] * 5, name="v"))
    assert p.missing == 5 and p.numeric is not None
    assert p.numeric.zeros == 5 and p.numeric.negatives == 5
    assert p.histogram and p.histogram["type"] == "bar"  # few unique values → bar chart


def test_histograms() -> None:
    p = profile_column(pd.Series(np.random.default_rng(0).normal(size=500), name="v"))
    assert p.histogram["type"] == "hist" and sum(p.histogram["counts"]) == 500
    cat = profile_column(pd.Series([f"c{i % 30}" for i in range(300)], name="c"))
    assert cat.histogram["labels"][-1].startswith("Other")
    dt = profile_column(pd.Series(pd.date_range("2024", periods=50, tz="UTC")), "t")
    assert dt.histogram["type"] == "time"


def test_unhashable_cells() -> None:
    p = profile_column(pd.Series([[1, 2], [1, 2], [3]], name="lists"))
    assert p.unique == 2


def test_split_profile_and_correlations() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "y": x * 2 + 1, "z": rng.normal(size=200), "s": ["a"] * 200})
    sp = profile_split(df, "train")
    assert sp.rows == 200 and sp.columns == 4
    assert sp.correlations and sp.correlations["method"] == "spearman"
    cols = sp.correlations["columns"]
    assert sp.correlations["matrix"][cols.index("x")][cols.index("y")] == pytest.approx(1.0)
    assert sp.column("x") is not None and sp.column("nope") is None


def test_profile_empty_frame() -> None:
    sp = profile_split(pd.DataFrame({"a": []}), "empty")
    assert sp.rows == 0 and sp.duplicate_rows == 0
