"""The in-browser app (docs/app) runs engine.py inside Pyodide. The same code runs
in CPython, so test it here with the file-system roots moved to a temp folder."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent / "docs" / "app" / "engine.py"


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("web_engine", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATA", tmp_path / "data")
    monkeypatch.setattr(module, "SAMPLES", tmp_path / "samples")
    return module


def test_sample_inspect_report_and_fix(engine):
    (path,) = engine.make_sample("customers")
    summary = json.loads(engine.inspect(path))
    assert summary["name"] == "customers.csv"
    assert summary["can_fix"] and summary["issues"] and summary["columns"]
    assert {"severity", "confidence", "why", "suggestion"} <= set(summary["issues"][0])
    assert "<html" in engine.report_html().lower()

    fixed = json.loads(engine.fix())
    assert fixed["actions"] and fixed["after"] > fixed["before"]
    assert Path(fixed["file"]).exists() and fixed["file_name"] == "customers_clean.csv"
    assert "import pandas as pd" in fixed["script"]


def test_train_test_files_and_target(engine):
    train, test = engine.make_sample("loans")
    summary = json.loads(engine.inspect(train, test, "defaulted"))
    assert summary["target"] == "defaulted" and not summary["can_fix"]
    assert [s["name"] for s in summary["splits"]] == ["train", "test"]
    assert any(i["code"].startswith("leakage") for i in summary["issues"])


def test_personal_data_is_masked(engine):
    (path,) = engine.make_sample("tickets")
    summary = engine.inspect(path)
    assert "privacy" in summary
    assert "@example" not in summary and "@example" not in engine.report_html()


def test_unknown_sample(engine):
    with pytest.raises(ValueError):
        engine.make_sample("nope")
