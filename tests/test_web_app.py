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


def test_every_listed_sample_can_be_made(engine):
    ids = [s["id"] for s in json.loads(engine.samples())]
    assert ids and all(engine.make_sample(i) for i in ids)
    with pytest.raises(ValueError):
        engine.make_sample("nope")


def test_inspect_report_and_fix(engine):
    (path,) = engine.make_sample("customers")
    out = json.loads(engine.inspect(path))
    summary = out["summary"]
    assert summary["name"] == "customers.csv" and summary["issues"] and summary["columns"]
    assert {"severity", "confidence", "why", "suggestion", "examples", "fix_code"} <= set(summary["issues"][0])
    assert "<html" in engine.report_html(out["report"]).lower()

    fixed = json.loads(engine.fix(path, summary["target"]))
    assert fixed["actions"] and fixed["after"] > fixed["before"]
    assert Path(fixed["file"]).exists() and fixed["file_name"] == "customers_clean.csv"
    assert "import pandas as pd" in fixed["script"]


def test_train_test_pair_and_target(engine):
    train, test = engine.make_sample("loans")
    summary = json.loads(engine.inspect(train, test, "defaulted"))["summary"]
    assert summary["target"] == "defaulted"
    assert [s["name"] for s in summary["splits"]] == ["train", "test"]
    assert any(i["code"].startswith("leakage") for i in summary["issues"])
    overlap = next(i for i in summary["issues"] if i["code"] == "leakage.split_overlap")
    assert overlap["examples"][0] == "index 600 (line 602 of test.csv)"


def test_sensitive_values_never_leave_the_engine(engine):
    (path,) = engine.make_sample("app_logs")
    out = engine.inspect(path)
    codes = {i["code"] for i in json.loads(out)["summary"]["issues"]}
    assert {"secrets.credentials", "privacy.email"} <= codes
    raw = Path(path).read_text()
    leaked = [line.split("key ")[1].split(",")[0] for line in raw.splitlines() if "for key AKIA" in line]
    assert leaked
    html = engine.report_html(json.loads(out)["report"])
    for secret in leaked:
        assert secret not in out and secret not in html
    assert "@example.com" not in out.replace("***@e***.com", "")


def test_remove_only_touches_app_files(engine, tmp_path):
    (path,) = engine.make_sample("flowers")
    engine.remove(path)
    assert not Path(path).exists()
    outside = tmp_path / "keep.csv"
    outside.write_text("a\n1\n")
    engine.remove(str(outside))
    assert outside.exists()


def test_findings_name_the_visitors_own_file(engine, tmp_path):
    # The app keeps the uploaded file name (spaces and accents included) in its own folder.
    train, test = engine.make_sample("loans")
    folder = tmp_path / "data" / "f1"
    folder.mkdir(parents=True)
    renamed = folder / "préstamos test 2026.csv"
    renamed.write_bytes(Path(test).read_bytes())
    summary = json.loads(engine.inspect(train, str(renamed), "defaulted"))["summary"]
    overlap = next(i for i in summary["issues"] if i["code"] == "leakage.split_overlap")
    assert overlap["examples"][0] == "index 600 (line 602 of préstamos test 2026.csv)"


def test_zip_of_captures(engine, tmp_path):
    import random
    import zipfile

    data = tmp_path / "data"
    data.mkdir()
    archive = data / "captures.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for i in range(1, 11):
            if i != 4:
                z.writestr(f"run/capture_{i:02d}.bin", random.Random(i).randbytes(4096 if i != 9 else 1000))
    out = json.loads(engine.inspect(str(archive)))
    summary = out["summary"]
    assert summary["kind"] == "files" and summary["files"]["count"] == 9
    assert summary["files"]["types"] == {".bin": 9}
    by_code = {i["code"]: i for i in summary["issues"]}
    assert by_code["files.size_mismatch"]["examples"][0].startswith("capture_09.bin: 1,000 bytes")
    assert by_code["files.size_mismatch"]["unit"] == "files"
    assert "capture_#.bin: 4" in by_code["files.sequence_gaps"]["examples"][0]
    assert "<html" in engine.report_html(out["report"]).lower()
    with pytest.raises(ValueError, match="on its own"):
        engine.inspect(str(archive), str(archive))
    with pytest.raises(ValueError, match="one table at a time"):
        engine.fix(str(archive))
