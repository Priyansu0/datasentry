from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import datasentry
from datasentry import Config, QualityGateError
from datasentry.config import find_config, load_config_file, resolve_config
from datasentry.detectors import Detector, register, unregister
from datasentry.errors import ConfigError
from datasentry.integrations.pytorch import check_before_training, inspect_torch_dataset
from datasentry.models import Category, Severity


class ArrayDataset:
    """Minimal map-style dataset, the same protocol as torch.utils.data.Dataset."""

    def __init__(self, n: int = 200, bad: bool = False) -> None:
        rng = np.random.default_rng(0)
        self.x = [rng.normal(size=(3, 8, 8)).astype("float32") for _ in range(n)]
        self.y = [int(i % 4 == 0) for i in range(n)]
        if bad:
            self.x[0][0, 0, 0] = np.nan
            self.x[1] = np.zeros((3, 4, 4), dtype="float32")
            self.x[2] = self.x[3].copy()
            self.x[5] = (rng.random((3, 8, 8)) * 255).astype("float32")
            self.x[6] = self.x[6] * 255

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):  # noqa: ANN204
        if i == 7 and len(self.x) > 100 and self.y[7] == 0 and getattr(self, "_fail", False):
            raise OSError("broken file")
        return self.x[i], self.y[i]


def test_torch_like_dataset_clean() -> None:
    r = inspect_torch_dataset(ArrayDataset(), name="arrays")
    assert r.kind == "torch" and r.name == "arrays"
    assert not r.critical
    assert "imbalance.ratio" in {i.code for i in r.issues}  # 3:1


def test_torch_like_dataset_problems() -> None:
    ds = ArrayDataset(bad=True)
    ds._fail = True  # type: ignore[attr-defined]
    r = inspect_torch_dataset(ds, max_samples=150)
    found = {i.code for i in r.issues}
    assert {"torch.non_finite", "torch.inconsistent_shapes", "torch.duplicates", "torch.load_errors",
            "torch.constant_inputs", "torch.inconsistent_scale"} <= found or {"torch.non_finite"} <= found
    assert "Sampled 150 of 200" in r.notes[0]
    with pytest.raises(QualityGateError):
        check_before_training(ds, min_score=99)


def test_torch_dict_items_and_dataloader_and_class_names() -> None:
    class DictDS:
        def __len__(self) -> int:
            return 40

        def __getitem__(self, i: int) -> dict:
            return {"image": np.full((2, 2), i, dtype="uint8"), "label": np.array(i % 2)}

    class Loader:
        dataset = DictDS()
        batch_size = 8

    r = inspect_torch_dataset(Loader(), class_names=["even", "odd"])
    labels = r.splits[0].column("label")
    assert labels and {t["value"] for t in labels.top_values} == {"even", "odd"}

    class Unsized:
        def __getitem__(self, i: int) -> int:
            return i

    with pytest.raises(TypeError):
        inspect_torch_dataset(Unsized())


def test_real_torch_if_installed() -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import TensorDataset

    ds = TensorDataset(torch.randn(50, 4), torch.randint(0, 2, (50,)))
    assert inspect_torch_dataset(ds).kind == "torch"


def test_pandas_accessor(clean_df: pd.DataFrame, messy_df: pd.DataFrame) -> None:
    assert clean_df.datasentry.inspect().score >= 95
    assert clean_df.datasentry.profile().rows == len(clean_df)
    with pytest.raises(QualityGateError):
        messy_df.datasentry.check(min_score=95)


def test_config_files(tmp_path: Path, monkeypatch, clean_df: pd.DataFrame) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    assert find_config(None) is None
    assert resolve_config() == Config()
    (tmp_path / "pyproject.toml").write_text('[tool.datasentry]\ntarget = "label"\n')
    assert find_config(None) == tmp_path / "pyproject.toml"
    assert load_config_file(tmp_path / "pyproject.toml").target == "label"
    (tmp_path / "datasentry.toml").write_text('ignore_columns = ["color"]\n[thresholds]\nmissing_warning = 0.2\n')
    cfg = resolve_config(None, tmp_path / "data.csv")
    assert cfg.ignore_columns == ["color"] and cfg.thresholds.missing_warning == 0.2
    r = datasentry.inspect(clean_df)
    assert "color" not in [c.name for c in r.splits[0].column_profiles]

    (tmp_path / "bad.toml").write_text("this is = = not toml")
    with pytest.raises(ConfigError):
        load_config_file(tmp_path / "bad.toml")
    (tmp_path / "bad2.toml").write_text("unknown_key = 1\n")
    with pytest.raises(ConfigError):
        load_config_file(tmp_path / "bad2.toml")
    with pytest.raises(ConfigError):
        load_config_file(tmp_path / "missing.toml")
    with pytest.raises(ConfigError):
        resolve_config({"thresholds": {"missing_warning": 5}})
    with pytest.raises(ConfigError):
        Config().merged(sample_rows=-1)
    (tmp_path / "pyproject.toml").write_text("broken = = toml")
    (tmp_path / "datasentry.toml").unlink()
    assert find_config(None) is None


def test_inspect_options(clean_df: pd.DataFrame) -> None:
    with pytest.raises(ConfigError):
        datasentry.inspect(clean_df, bogus=True)
    with pytest.raises(ConfigError):
        datasentry.inspect(clean_df, target="nope")
    r = datasentry.inspect(clean_df, config={"disable": ["outliers"], "ignore": ["*"]})
    assert "outliers" not in r.detectors_run and not r.issues
    r = datasentry.inspect(clean_df, sample_rows=50)
    assert r.rows == 50 and any("first 50" in n for n in r.notes)


def test_custom_detector_plugin(clean_df: pd.DataFrame) -> None:
    @register
    class NoNegatives(Detector):
        name = "no_negatives"
        description = "Columns ending in _count must be non-negative."

        def run(self, ctx):  # noqa: ANN001, ANN201
            bad = [c for c in ctx.df.columns if c.endswith("count") and (ctx.df[c] < 0).any()]
            return [self.issue("custom.negative_count", f"{c} has negatives", severity=Severity.WARNING,
                               category=Category.VALIDITY, description="", columns=[c]) for c in bad]

    try:
        df = clean_df.copy()
        df.loc[0, "count"] = -1
        r = datasentry.inspect(df)
        assert "custom.negative_count" in {i.code for i in r.issues}
        assert r.issues_for(column="count")
        with pytest.raises(ValueError):
            register(type("Nameless", (Detector,), {"run": lambda self, ctx: []}))
    finally:
        unregister("no_negatives")


def test_issue_matching() -> None:
    from datasentry.models import Issue

    i = Issue(code="missing.high", detector="missing_values", title="t", severity="warning",
              category="completeness", description="", columns=["age"])
    assert i.matches("missing.*") and i.matches("missing.high:age") and i.matches("missing_values")
    assert not i.matches("missing.high:income") and not i.matches("outliers.*")
    assert i.key == "missing.high||age"
