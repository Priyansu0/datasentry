from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import datasentry
from datasentry.errors import DataSentryError
from datasentry.fixer import FIXABLE, fix


@pytest.fixture
def dirty(rng: np.random.Generator) -> pd.DataFrame:
    n = 300
    df = pd.DataFrame({
        "age": rng.integers(20, 70, n).astype(float),
        "city": rng.choice(["Paris", "London", "Berlin"], n),
        "price": [f"{v:,.2f}" for v in rng.uniform(1000, 5000, n)],
        "joined": pd.date_range("2023-01-01", periods=n).strftime("%Y-%m-%d"),
        "status": rng.choice(["active", "inactive"], n),
        "const": "x",
        "empty": np.nan,
        "score": rng.normal(0, 1, n),
        "label": rng.choice(["a", "b"], n),
    })
    df.loc[:20, "city"] = "paris "
    df.loc[30:40, "status"] = "N/A"
    df.loc[50:60, "age"] = -999
    df.loc[70, "score"] = np.inf
    return pd.concat([df, df.iloc[:15]], ignore_index=True)


def test_fix_applies_safe_fixes(dirty: pd.DataFrame) -> None:
    result = fix(dirty, target="label")
    codes = {a.code for a in result.actions}
    assert {"duplicates.rows", "types.constant", "missing.empty_column", "missing.disguised",
            "types.inconsistent_categories", "types.numeric_as_text", "types.dates_as_text",
            "outliers.infinite"} <= codes
    df = result.df
    assert "const" not in df.columns and "empty" not in df.columns
    assert set(df["city"].dropna()) == {"Paris", "London", "Berlin"}  # most common spelling kept
    assert pd.api.types.is_numeric_dtype(df["price"])
    assert pd.api.types.is_datetime64_any_dtype(df["joined"])
    assert not df.duplicated().any()
    assert (df["status"] == "N/A").sum() == 0
    assert np.isfinite(df["score"].dropna()).all()
    # Suspected issues are not applied by default
    assert (df["age"] == -999).any()
    assert any(i.code == "missing.sentinel" for i in result.needs_review)
    assert result.after is not None and result.after.score > result.before.score
    assert "fixes applied" in result.summary() and "FixResult" in repr(result)


def test_fix_include_suspected(dirty: pd.DataFrame) -> None:
    result = fix(dirty, target="label", include_suspected=True, reinspect=False)
    assert not (result.df["age"] == -999).any()
    assert result.after is None


def test_script_reproduces_result(dirty: pd.DataFrame, tmp_path: Path) -> None:
    src = tmp_path / "dirty.csv"
    dirty.to_csv(src, index=False)
    result = fix(src, target="label")
    out = tmp_path / "dirty.clean.csv"
    script = tmp_path / "clean.py"
    result.save(out, script=script)
    code = script.read_text()
    assert "import pandas as pd" in code and "dirty.csv" in code and "dirty.clean.csv" in code
    ns: dict = {}
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(code, str(script), "exec"), ns)  # noqa: S102
    finally:
        os.chdir(cwd)
    pd.testing.assert_frame_equal(
        ns["df"].reset_index(drop=True), result.df.reset_index(drop=True), check_dtype=False
    )


def test_fix_never_drops_target(rng: np.random.Generator) -> None:
    df = pd.DataFrame({"x": rng.normal(size=100), "label": "same"})
    result = fix(df, target="label", reinspect=False)
    assert "label" in result.df.columns


def test_fix_clean_data_is_untouched(clean_df: pd.DataFrame) -> None:
    result = fix(clean_df, target="label")
    assert result.actions == []
    pd.testing.assert_frame_equal(result.df, clean_df)


def test_fix_rejects_splits_and_images(split_dir: Path, image_dir: Path) -> None:
    with pytest.raises(DataSentryError):
        fix(split_dir)
    with pytest.raises(DataSentryError):
        fix(image_dir)


def test_fix_sdk_entry_point(dirty: pd.DataFrame) -> None:
    result = datasentry.fix(dirty, target="label", reinspect=False)
    assert result.changed
    assert all(a.code in FIXABLE for a in result.actions)
    assert result.actions[0].to_dict()["code"]


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".parquet"])
def test_write_formats(tmp_path: Path, clean_df: pd.DataFrame, suffix: str) -> None:
    from datasentry.io.writer import read_code, write_code, write_table

    p = write_table(clean_df, tmp_path / f"out{suffix}")
    back = datasentry.load(p).combined()
    assert len(back) == len(clean_df)
    assert "pd.read_" in read_code(p) and "df.to_" in write_code(p)


def test_write_unknown_format(tmp_path: Path, clean_df: pd.DataFrame) -> None:
    from datasentry.io.writer import write_table

    with pytest.raises(DataSentryError):
        write_table(clean_df, tmp_path / "out.xyz")
