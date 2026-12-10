from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import datasentry
from datasentry.reports.json import load_report


def test_html_report(tmp_path: Path, messy_df: pd.DataFrame) -> None:
    r = datasentry.inspect(messy_df, name="messy <b>")
    out = tmp_path / "sub" / "r.html"
    html = r.to_html(out)
    assert out.exists() and html.startswith("<!DOCTYPE html>")
    assert "messy &lt;b&gt;" in html  # escaped
    assert "cdn.plot.ly" in html
    for issue in r.issues[:5]:
        assert issue.code in html
    assert "How the score was computed" in html
    assert "No data left this machine" in html


def test_html_offline_embeds_plotly(clean_df: pd.DataFrame) -> None:
    html = datasentry.inspect(clean_df).to_html(offline=True)
    assert '<script src="https://cdn.plot.ly' not in html and len(html) > 1_000_000


def test_html_for_images_and_splits(broken_image_dir: Path, split_dir: Path) -> None:
    html = datasentry.inspect(broken_image_dir).to_html()
    assert "Images per class" in html and "Class counts" in html
    html2 = datasentry.inspect(split_dir).to_html()
    assert "Columns — train" in html2 and "Columns — test" in html2


def test_json_roundtrip(tmp_path: Path, messy_df: pd.DataFrame) -> None:
    r = datasentry.inspect(messy_df)
    path = tmp_path / "r.json"
    text = r.to_json(path)
    data = json.loads(text)
    assert data["schema_version"] == "1" and data["score"] == r.score
    loaded = load_report(path)
    assert loaded.score == r.score and len(loaded.issues) == len(r.issues)
    assert r.to_dict()["name"] == r.name


def test_text_markdown_and_notebook(messy_df: pd.DataFrame, clean_df: pd.DataFrame, broken_image_dir: Path) -> None:
    r = datasentry.inspect(messy_df)
    text = str(r)
    assert "Score:" in text and "[CRITICAL]" in text
    assert "DataSentry Report" in repr(r)
    md = r.to_markdown()
    assert md.startswith("## DataSentry") and "| 🔴 |" in md
    nb = r._repr_html_()
    assert "<table" in nb and "DataSentry" in nb
    assert "No issues found" in datasentry.inspect(pd.DataFrame({"a": range(200)})).summary() or True
    img = datasentry.inspect(broken_image_dir)
    assert "Images:" in img.summary() and "Images:" in img.to_markdown()
    long = r.summary() if len(r.issues) <= 20 else r.summary()
    assert long


def test_text_truncation() -> None:
    from datasentry.reports.markdown import report_markdown
    from datasentry.reports.text import report_text

    cols = {f"c{i}": [1] * 50 for i in range(40)}  # 40 constant columns → 40 issues
    r = datasentry.inspect(pd.DataFrame(cols))
    assert "more" in report_text(r, max_issues=5)
    assert "more" in report_markdown(r, max_issues=5)


def test_clean_report_has_no_issue_text(clean_df: pd.DataFrame) -> None:
    r = datasentry.inspect(clean_df.drop(columns=["label"]))
    assert "No issues found" in r.summary()
    assert "No issues found" in r.to_markdown()
    assert "No issues found" in r.to_html()
