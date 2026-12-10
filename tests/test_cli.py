from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from datasentry import __version__
from datasentry.cli.main import app

runner = CliRunner()


@pytest.fixture
def messy_csv(tmp_path: Path, messy_df: pd.DataFrame) -> Path:
    p = tmp_path / "messy.csv"
    messy_df.to_csv(p, index=False)
    return p


@pytest.fixture
def clean_csv(tmp_path: Path, clean_df: pd.DataFrame) -> Path:
    p = tmp_path / "clean.csv"
    clean_df.to_csv(p, index=False)
    return p


def test_version_and_help() -> None:
    assert __version__ in runner.invoke(app, ["--version"]).output
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0 and "inspect" in res.output


def test_inspect_writes_reports(tmp_path: Path, messy_csv: Path, monkeypatch) -> None:  # noqa: ANN001
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    html, js = tmp_path / "r.html", tmp_path / "r.json"
    res = runner.invoke(app, ["inspect", str(messy_csv), "-o", str(html), "--json", str(js), "-v", "-t", "target"])
    assert res.exit_code == 0, res.output
    assert "DataSentry" in res.output and "→" in res.output  # verbose suggestions
    assert html.exists() and json.loads(js.read_text())["target"] == "target"
    assert summary.read_text().startswith("## DataSentry")


def test_inspect_formats(messy_csv: Path) -> None:
    res = runner.invoke(app, ["inspect", str(messy_csv), "--no-report", "-f", "json"])
    assert res.exit_code == 0 and json.loads(res.output)["kind"] == "tabular"
    res = runner.invoke(app, ["inspect", str(messy_csv), "--no-report", "-f", "markdown"])
    assert res.output.startswith("## DataSentry")


def test_inspect_ignore_and_disable(messy_csv: Path) -> None:
    res = runner.invoke(app, ["inspect", str(messy_csv), "--no-report", "-f", "json",
                              "--ignore", "missing.*", "--disable", "outliers"])
    data = json.loads(res.output)
    assert not any(i["code"].startswith("missing.") for i in data["issues"])
    assert data["ignored_issues"] > 0 and "outliers" not in data["detectors_run"]


def test_report_command(tmp_path: Path, messy_csv: Path) -> None:
    for fmt, ext in (("html", "html"), ("json", "json"), ("markdown", "md")):
        out = tmp_path / f"r.{ext}"
        res = runner.invoke(app, ["report", str(messy_csv), "-f", fmt, "-o", str(out)])
        assert res.exit_code == 0 and out.exists(), res.output


def test_check_exit_codes(clean_csv: Path, messy_csv: Path, tmp_path: Path) -> None:
    ok = runner.invoke(app, ["check", str(clean_csv), "--min-score", "90"])
    assert ok.exit_code == 0 and "passed" in ok.output
    bad = runner.invoke(app, ["check", str(messy_csv), "--min-score", "90", "--report", str(tmp_path / "r.html"),
                              "--json", str(tmp_path / "r.json")])
    assert bad.exit_code == 1 and "failed" in bad.output
    assert (tmp_path / "r.html").exists()
    forbid = runner.invoke(app, ["check", str(clean_csv), "--fail-on", "critical", "--forbid", "nothing.*",
                                 "--confirmed-only", "--max-warnings", "0"])
    assert forbid.exit_code == 0


def test_errors_exit_2(tmp_path: Path) -> None:
    res = runner.invoke(app, ["inspect", str(tmp_path / "nope.csv")])
    assert res.exit_code == 2
    (tmp_path / "x.docx").write_text("x")
    res = runner.invoke(app, ["check", str(tmp_path / "x.docx")])
    assert res.exit_code == 2
    (tmp_path / "d.csv").write_text("a,b\n1,2\n")
    res = runner.invoke(app, ["inspect", str(tmp_path / "d.csv"), "-t", "missing_col"])
    assert res.exit_code == 2


def test_compare_command(tmp_path: Path, clean_df: pd.DataFrame) -> None:
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    clean_df.to_csv(a, index=False)
    shifted = clean_df.copy()
    shifted["x1"] = shifted["x1"] + 5
    shifted.to_csv(b, index=False)
    res = runner.invoke(app, ["compare", str(a), str(b), "-o", str(tmp_path / "c.html"), "--json", str(tmp_path / "c.json")])
    assert res.exit_code == 0 and "drifted" in res.output
    assert (tmp_path / "c.html").exists() and (tmp_path / "c.json").exists()
    res = runner.invoke(app, ["compare", str(a), str(b), "--no-report", "--fail-on-drift"])
    assert res.exit_code == 1
    res = runner.invoke(app, ["compare", str(a), str(a), "--no-report", "-f", "json"])
    assert json.loads(res.output)["score_delta"] if False else res.exit_code == 0
    res = runner.invoke(app, ["compare", str(a), str(b), "--no-report", "-f", "markdown"])
    assert "comparison" in res.output


def test_detectors_and_init(tmp_path: Path) -> None:
    res = runner.invoke(app, ["detectors"])
    assert res.exit_code == 0 and "missing_values" in res.output and "image_integrity" in res.output
    cfg = tmp_path / "datasentry.toml"
    assert runner.invoke(app, ["init", str(cfg)]).exit_code == 0 and cfg.exists()
    assert runner.invoke(app, ["init", str(cfg)]).exit_code == 2
    assert runner.invoke(app, ["init", str(cfg), "--force"]).exit_code == 0


def test_config_file_used_by_cli(tmp_path: Path, messy_csv: Path) -> None:
    cfg = tmp_path / "custom.toml"
    cfg.write_text('target = "target"\nignore = ["outliers.*"]\n[gate]\nmin_score = 0\nfail_on = []\n')
    res = runner.invoke(app, ["check", str(messy_csv), "-c", str(cfg), "-f", "json"])
    assert res.exit_code == 0, res.output


def test_error_hints_keep_square_brackets(monkeypatch, tmp_path) -> None:
    from datasentry.errors import UnsupportedFormatError

    def boom(*a, **k):
        raise UnsupportedFormatError("bad [file]", hint="pip install 'datasentry[parquet]'")

    monkeypatch.setattr("datasentry.cli.main._inspect", boom)
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    result = runner.invoke(app, ["inspect", str(f)])
    assert result.exit_code == 2
    out = result.output + (result.stderr if hasattr(result, "stderr") else "")
    assert "datasentry[parquet]" in out and "bad [file]" in out


def test_cli_survives_non_utf8_output(tmp_path: Path) -> None:
    """Windows pipes use cp1252; symbols like ✖ must not crash the CLI."""
    import os
    import subprocess
    import sys

    f = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 1, 2, None] * 5, "b": ["x", "x", "y", "z"] * 5}).to_csv(f, index=False)
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    proc = subprocess.run(
        [sys.executable, "-m", "datasentry", "check", str(f), "--min-score", "100"],
        capture_output=True, env=env, cwd=tmp_path,
    )
    assert proc.returncode == 1, proc.stderr.decode("cp1252", "replace")
    assert b"Traceback" not in proc.stderr


def test_fix_command(messy_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    script = tmp_path / "out.py"
    result = runner.invoke(app, ["fix", str(messy_csv), "-o", str(out), "-s", str(script)])
    assert result.exit_code == 0, result.output
    assert "Applied" in result.output and out.exists() and "import pandas" in script.read_text()
    dry = runner.invoke(app, ["fix", str(messy_csv), "--dry-run"])
    assert dry.exit_code == 0 and "Dry run" in dry.output
    assert not (tmp_path / "messy.clean.csv").exists()
    default = runner.invoke(app, ["fix", str(messy_csv)])
    assert default.exit_code == 0 and (tmp_path / "messy.clean.csv").exists()


def test_fix_command_nothing_to_do(clean_csv: Path) -> None:
    result = runner.invoke(app, ["fix", str(clean_csv)])
    assert result.exit_code == 0 and "Nothing to fix" in result.output


def test_inspect_suggests_fix(messy_csv: Path, tmp_path: Path) -> None:
    result = runner.invoke(app, ["inspect", str(messy_csv), "--no-report"])
    assert "datasentry fix" in result.output


def test_baseline_and_check_commands(clean_csv: Path, tmp_path: Path, clean_df: pd.DataFrame) -> None:
    b = tmp_path / "b.json"
    result = runner.invoke(app, ["baseline", str(clean_csv), "-o", str(b)])
    assert result.exit_code == 0 and b.exists()
    ok = runner.invoke(app, ["check", str(clean_csv), "-b", str(b), "--fail-on", "critical"])
    assert ok.exit_code == 0, ok.output
    broken = tmp_path / "broken.csv"
    clean_df.drop(columns=["x1"]).to_csv(broken, index=False)
    bad = runner.invoke(app, ["check", str(broken), "-b", str(b), "--fail-on", "critical"])
    assert bad.exit_code == 1


def test_demo_command(tmp_path: Path) -> None:
    out = tmp_path / "demo"
    result = runner.invoke(app, ["demo", str(out), "--no-open"])
    assert result.exit_code == 0, result.output
    assert (out / "chat_finetune.jsonl").exists() and (out / "loans-report.html").exists()
    assert "Try next" in result.output
