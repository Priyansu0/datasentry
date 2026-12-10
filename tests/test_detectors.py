from __future__ import annotations

import numpy as np
import pandas as pd
from conftest import codes

import datasentry
from datasentry.models import Confidence, Severity


def test_clean_dataset_has_no_problems(clean_df: pd.DataFrame) -> None:
    r = datasentry.inspect(clean_df)
    assert r.target == "label" and r.target_inferred
    assert not r.critical and not r.warnings, [i.title for i in r.issues]
    assert r.score >= 95 and r.grade == "A"


def test_messy_dataset(messy_df: pd.DataFrame) -> None:
    r = datasentry.inspect(messy_df, target="target")
    found = codes(r)
    for expected in [
        "missing.high", "missing.empty_column", "missing.disguised", "duplicates.rows",
        "types.constant", "types.inconsistent_categories", "outliers.extreme",
        "imbalance.ratio", "leakage.target_proxy",
    ]:
        assert expected in found, expected
    age = r.issues_for(code="missing.high", column="age")[0]
    assert age.severity == Severity.CRITICAL
    leak = r.issues_for(code="leakage.target_proxy")[0]
    assert leak.confidence == Confidence.SUSPECTED and "leak" in leak.columns
    assert r.score < 60


def test_missing_low_target_and_sparse_rows() -> None:
    n = 200
    df = pd.DataFrame({c: np.arange(n, dtype=float) % 17 for c in "abcdef"})
    df["label"] = ["x", "y"] * (n // 2)
    df.loc[0, "a"] = np.nan
    df.loc[1:6, "label"] = np.nan
    df.loc[10:16, ["a", "b", "c", "d"]] = np.nan  # 3.5% of rows, each >50% empty
    r = datasentry.inspect(df)
    assert {"missing.low", "missing.target", "missing.sparse_rows"} <= codes(r)


def test_numeric_sentinel() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(50, 5, 400)
    v[:20] = -999
    r = datasentry.inspect(pd.DataFrame({"v": v}))
    assert "missing.sentinel" in codes(r)
    assert "outliers.extreme" not in codes(r)  # the sentinel is not double-counted


def test_weak_tokens_only_when_rare() -> None:
    common = pd.DataFrame({"status": ["none"] * 60 + ["active"] * 40})
    assert "missing.disguised" not in codes(datasentry.inspect(common))
    rare = pd.DataFrame({"status": ["unknown"] * 5 + ["active"] * 95})
    assert "missing.disguised" in codes(datasentry.inspect(rare))


def test_duplicates_ignoring_ids_and_conflicts() -> None:
    df = pd.DataFrame({
        "row_id": range(40),
        "a": [1, 2, 3, 4] * 10,
        "b": ["x", "y", "x", "y"] * 10,
        "label": [0, 1] * 20,
    })
    df.loc[0, "label"] = 1  # conflicts with rows that share features
    r = datasentry.inspect(df, id_columns=["row_id"])
    assert {"duplicates.ignoring_ids", "duplicates.conflicting_labels"} <= codes(r)


def test_duplicate_columns() -> None:
    df = pd.DataFrame({"a": range(50), "b": range(50), "c": np.arange(50) * 2.0})
    r = datasentry.inspect(df)
    dup = r.issues_for(code="duplicates.columns")
    assert dup and dup[0].columns == ["a", "b"]


def test_type_issues() -> None:
    n = 120
    df = pd.DataFrame({
        "mixed": [1, "1", 2.5] * (n // 3),
        "num_text": [str(i) for i in range(n)],
        "bad_num": [str(i) for i in range(n - 3)] + ["n/a!", "abc", "x"],
        "dates": [f"2024-01-{i % 28 + 1:02d}" for i in range(n)],
        "near_const": ["a"] * (n - 1) + ["b"],
        "hi_card": [f"cat{i % 80}" for i in range(n)],
    })
    found = codes(datasentry.inspect(df))
    assert {"types.mixed", "types.numeric_as_text", "types.invalid_numbers", "types.dates_as_text",
            "types.near_constant", "types.high_cardinality"} <= found


def test_outliers_and_infinite() -> None:
    rng = np.random.default_rng(3)
    v = rng.normal(10, 1, 500)
    v[0] = np.inf
    heavy = rng.standard_t(1, 500) * 100  # very heavy tails, negative values → no log scale
    r = datasentry.inspect(pd.DataFrame({"v": v, "heavy": heavy}))
    assert {"outliers.infinite", "outliers.heavy_tail"} <= codes(r)


def test_lognormal_is_not_flagged() -> None:
    rng = np.random.default_rng(4)
    r = datasentry.inspect(pd.DataFrame({"price": rng.lognormal(3, 1, 2000)}))
    assert not r.issues_for(code="outliers.*")


def test_imbalance_variants() -> None:
    single = pd.DataFrame({"x": range(30), "label": ["a"] * 30})
    assert "imbalance.single_class" in codes(datasentry.inspect(single))
    rare = pd.DataFrame({"x": range(200), "label": ["a"] * 120 + ["b"] * 77 + ["c"] * 3})
    r = datasentry.inspect(rare)
    assert {"imbalance.rare_classes", "imbalance.ratio"} <= codes(r)
    assert r.issues_for(code="imbalance.ratio")[0].severity == Severity.CRITICAL
    regression = pd.DataFrame({"x": range(100), "target": np.linspace(0, 1, 100)})
    r = datasentry.inspect(regression)
    assert any(s.detector == "imbalance" for s in r.skipped_detectors)


def test_leakage_variants() -> None:
    rng = np.random.default_rng(5)
    n = 400
    y = rng.choice(["a", "b"], n)
    df = pd.DataFrame({
        "noise": rng.normal(size=n),
        "label_encoded": (y == "a").astype(int),
        "label": y,
    })
    found = codes(datasentry.inspect(df))
    assert {"leakage.target_proxy", "leakage.name_echo"} <= found

    ordered = pd.DataFrame({"record_id": range(n), "v": rng.normal(size=n), "label": sorted(y)})
    found = codes(datasentry.inspect(ordered))
    assert {"leakage.sorted_by_target", "leakage.id_predicts_target"} <= found

    x = rng.normal(size=n)
    reg = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "target": x * 3.0 + rng.normal(0, 0.01, n)})
    assert "leakage.target_proxy" in codes(datasentry.inspect(reg))


def test_no_leakage_on_honest_features(clean_df: pd.DataFrame) -> None:
    assert not datasentry.inspect(clean_df).issues_for(category="leakage")


def test_structure_checks() -> None:
    r = datasentry.inspect(pd.DataFrame({"a": [], "b": []}))
    assert "structure.empty" in codes(r)
    small = pd.DataFrame({"Unnamed: 0": range(30), " price": np.arange(30.0) % 7})
    found = codes(datasentry.inspect(small))
    assert {"structure.small", "structure.index_column", "structure.column_names"} <= found
    wide = pd.DataFrame(np.random.default_rng(0).normal(size=(150, 40)), columns=[f"f{i}" for i in range(40)])
    assert "structure.wide" in codes(datasentry.inspect(wide))


def test_redundant_features_spearman_is_robust_to_outliers() -> None:
    rng = np.random.default_rng(6)
    a = rng.gamma(2, 30, 500)
    b = a * 100
    a[0] = 1e7  # one typo destroys Pearson (r≈0.05) but not Spearman
    r = datasentry.inspect(pd.DataFrame({"a": a, "b": b}))
    assert "correlation.redundant" in codes(r)


def test_broken_detector_is_reported_not_raised(clean_df: pd.DataFrame, monkeypatch) -> None:  # noqa: ANN001
    from datasentry.detectors.outliers import OutliersDetector

    def boom(self, ctx):  # noqa: ANN001, ANN202
        raise RuntimeError("kaboom")

    monkeypatch.setattr(OutliersDetector, "run", boom)
    r = datasentry.inspect(clean_df)
    assert any(s.detector == "outliers" and "kaboom" in s.reason for s in r.skipped_detectors)


def test_debug_mode_reraises(clean_df: pd.DataFrame, monkeypatch) -> None:  # noqa: ANN001
    import pytest

    from datasentry.detectors.outliers import OutliersDetector

    monkeypatch.setattr(OutliersDetector, "run", lambda self, ctx: 1 / 0)
    monkeypatch.setenv("DATASENTRY_DEBUG", "1")
    with pytest.raises(ZeroDivisionError):
        datasentry.inspect(clean_df)
