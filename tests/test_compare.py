from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import datasentry
from datasentry.core.stats import (
    categorical_psi,
    drift_level,
    ks_2samp,
    numeric_psi,
    psi_from_counts,
)
from datasentry.errors import DataSentryError


def test_stats() -> None:
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 2000))
    assert numeric_psi(a, pd.Series(rng.normal(0, 1, 2000))) < 0.05
    assert numeric_psi(a, pd.Series(rng.normal(2, 1, 2000))) > 0.25
    d, p = ks_2samp(a, pd.Series(rng.normal(0, 1, 2000)))
    assert d < 0.06 and p > 0.01
    d, p = ks_2samp(a, pd.Series(rng.normal(1, 1, 2000)))
    assert d > 0.3 and p < 1e-6
    assert ks_2samp(pd.Series([], dtype=float), a) == (0.0, 1.0)
    assert categorical_psi(pd.Series(list("aabb")), pd.Series(list("aabb"))) < 1e-6
    assert categorical_psi(pd.Series(list("aaab")), pd.Series(list("bbbc"))) > 0.25
    assert psi_from_counts(np.array([0, 0]), np.array([1, 1])) == 0.0
    assert numeric_psi(pd.Series([], dtype=float), a) == 0.0
    assert numeric_psi(pd.Series([1.0] * 10), pd.Series([1.0] * 10)) == pytest.approx(0, abs=1e-6)
    assert [drift_level(x) for x in (0.01, 0.15, 0.4)] == ["none", "moderate", "significant"]


def test_compare_tabular(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 1000
    old = pd.DataFrame({
        "id": range(n), "x": rng.normal(0, 1, n), "plan": rng.choice(["a", "b"], n),
        "gone": 1, "label": rng.choice([0, 1], n, p=[0.8, 0.2]),
    })
    new = old.drop(columns=["gone"]).copy()
    new["x"] = rng.normal(1.5, 1, n)
    new["plan"] = rng.choice(["a", "b", "c"], n)
    new["extra"] = 5
    new["label"] = rng.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2])
    new.loc[: n // 3, "plan"] = None
    cmp = datasentry.compare(old, new, target="label", old_name="v1", new_name="v2")
    assert cmp.removed_columns == ["gone"] and cmp.added_columns == ["extra"]
    drift = {d.column: d for d in cmp.column_drift}
    assert drift["x"].drift == "significant" and drift["x"].ks_statistic > 0.3
    assert "c" in drift["plan"].new_categories and drift["plan"].missing_new > 0.3
    titles = " | ".join(c.title for c in cmp.changes)
    assert "removed" in titles and "Label distribution" in titles and "new label" in titles
    assert cmp.drifted_columns and "Comparison" in repr(cmp)
    assert "→" in cmp.summary() and cmp.to_markdown().startswith("## DataSentry comparison")
    html = cmp.to_html(tmp_path / "c.html")
    assert "Distribution drift" in html and (tmp_path / "c.html").exists()
    assert '"old_score"' in cmp.to_json()


def test_compare_no_change_and_same_names(tmp_path: Path, clean_df: pd.DataFrame) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    clean_df.to_csv(a / "data.csv", index=False)
    clean_df.to_csv(b / "data.csv", index=False)
    cmp = datasentry.compare(a / "data.csv", b / "data.csv")
    assert cmp.old_name.endswith("(old)") and not cmp.drifted_columns
    assert cmp.score_delta == 0 and not cmp.new_issues
    assert "No meaningful changes" in cmp.to_html()


def test_compare_score_drop_and_row_change(clean_df: pd.DataFrame, messy_df: pd.DataFrame) -> None:
    worse = clean_df.copy()
    worse.loc[:250, "x1"] = np.nan
    worse = pd.concat([worse] * 2, ignore_index=True)
    cmp = datasentry.compare(clean_df, worse)
    titles = [c.title for c in cmp.changes]
    assert any("Quality score fell" in t for t in titles)
    assert any("Row count grew" in t for t in titles)
    better = datasentry.compare(worse, clean_df)
    assert any("improved" in c.title for c in better.changes)


def test_compare_images(image_dir: Path, tmp_path: Path) -> None:
    from conftest import make_image

    new = tmp_path / "new"
    shutil.copytree(image_dir, new)
    shutil.move(str(new / "train" / "cat" / "cat0.png"), str(new / "train" / "dog" / "cat0.png"))
    make_image(new / "train" / "fox" / "f.png", seed=4242)
    (new / "train" / "dog" / "dog1.png").unlink()
    cmp = datasentry.compare(image_dir, new)
    assert cmp.kind == "image" and cmp.image_changes
    assert cmp.image_changes["relabeled_count"] == 1
    assert cmp.image_changes["added"] == 1 and cmp.image_changes["removed"] == 1
    assert any("New classes" in c.title for c in cmp.changes)
    assert cmp.to_html()


def test_compare_mismatched_kinds(image_dir: Path, clean_df: pd.DataFrame) -> None:
    with pytest.raises(DataSentryError):
        datasentry.compare(clean_df, image_dir)


def test_dataframe_accessor_compare(clean_df: pd.DataFrame) -> None:
    assert clean_df.datasentry.compare(clean_df).score_delta == 0
