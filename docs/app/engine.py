"""Bridge between the web app and DataSentry, run inside Pyodide.

Every function takes and returns plain JSON-friendly values. Files live in
Pyodide's in-memory file system for the current browser session only; nothing
is sent to a server. Reports returned here are already redacted: personal data
and credentials are masked before anything reaches the page.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import datasentry
from datasentry import demo
from datasentry.io.loader import TabularDataset
from datasentry.io.writer import write_table
from datasentry.models import Report

DATA = Path("/data")
SAMPLES = Path("/samples")
WRITABLE = {".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet"}

SAMPLE_SETS = {
    "app_logs": ("Application log export", "Leaked API keys, tokens and passwords, personal data and confidential notes."),
    "tickets": ("Support tickets", "Customer emails and phone numbers inside free text, repeated messages, HTML."),
    "customers": ("Customer records", "Duplicates, placeholders, inconsistent spellings and mistyped columns."),
    "loans": ("Loan train/test split", "Rows and applicants shared between training and test data, a leaked feature."),
    "flowers": ("Labelled flowers", "Eight deliberately wrong labels."),
}


def _none(value):
    """Pyodide passes JavaScript null as a JsNull object, not None."""
    return value or None


def _split(path: str):
    """The single table in ``path`` and the file it came from (so findings can name a line)."""
    loaded = datasentry.load(path)
    key = next(iter(loaded.splits))
    return loaded.splits[key], loaded.files.get(key)


def _issue(i) -> dict:
    return {
        "code": i.code,
        "detector": i.detector,
        "title": i.title,
        "severity": i.severity.value,
        "confidence": i.confidence.value,
        "category": i.category.value,
        "description": i.description,
        "why": i.why_it_matters,
        "suggestion": i.suggestion,
        "fix_code": i.fix_code,
        "columns": i.columns,
        "split": i.split,
        "rows": i.affected_rows,
        "fraction": i.affected_fraction,
        "unit": i.unit,
        "examples": i.example_labels()[:5],
    }


def _summary(report: Report) -> dict:
    fp = report.files_profile
    return {
        "name": report.name,
        "kind": report.kind,
        "files": None if fp is None else {
            "count": fp.total_files, "bytes": fp.total_bytes,
            "types": {ext: t.files for ext, t in fp.types.items()},
        },
        "score": round(report.score, 1),
        "grade": report.grade,
        "target": report.target,
        "target_inferred": report.target_inferred,
        "columns": [c.name for c in report.splits[0].column_profiles] if report.splits else [],
        "splits": [{"name": s.name, "rows": s.rows, "columns": s.columns} for s in report.splits],
        "category_scores": report.category_scores,
        "notes": report.notes,
        "duration": round(report.duration_seconds, 2),
        "version": report.datasentry_version,
        "issues": [_issue(i) for i in report.issues],
    }


def samples() -> str:
    return json.dumps([{"id": k, "name": v[0], "description": v[1]} for k, v in SAMPLE_SETS.items()])


def make_sample(name: str) -> list[str]:
    """Write one of the built-in sample datasets and return its file paths."""
    SAMPLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    frames = {
        "customers": ("customers.csv", demo.messy_customers),
        "tickets": ("support_tickets.csv", demo.support_tickets),
        "flowers": ("flowers_noisy.csv", demo.noisy_flowers),
        "app_logs": ("app_logs.csv", demo.app_logs),
    }
    if name in frames:
        file_name, make = frames[name]
        make(rng).to_csv(SAMPLES / file_name, index=False)
        return [str(SAMPLES / file_name)]
    if name == "loans":
        demo.leaky_loans(rng, SAMPLES)
        return [str(SAMPLES / "loans" / "train.csv"), str(SAMPLES / "loans" / "test.csv")]
    raise ValueError(f"Unknown sample '{name}'")


def inspect(main: str, test: str | None = None, target: str | None = None) -> str:
    """Inspect ``main`` (with ``test`` as a held-out split) and return the summary and full report."""
    test, target = _none(test), _none(target)
    name = Path(main).name
    if test and any(Path(p).suffix.lower() == ".zip" for p in (main, test)):
        raise ValueError("Scan a .zip file on its own. To check a train/test pair, put train and test "
                         "files (or folders) in one zip.")
    if test:
        (train_df, train_file), (test_df, test_file) = _split(main), _split(test)
        name = f"{name} + {Path(test).name}"
        source = TabularDataset(
            name=name, splits={"train": train_df, "test": test_df}, source=name, is_split=True,
            files={k: f for k, f in (("train", train_file), ("test", test_file)) if f is not None},
        )
    else:
        source = main
    report = datasentry.inspect(source, target=target, name=name)
    return json.dumps({"summary": _summary(report), "report": report.model_dump_json()})


def report_html(report_json: str) -> str:
    """Render a stored (already redacted) report as a self-contained HTML page."""
    return Report.model_validate_json(report_json).to_html(offline=True)


def fix(main: str, target: str | None = None, include_suspected: bool = False) -> str:
    """Apply the safe fixes to ``main`` and return the cleaned file and script."""
    source = Path(main)
    if source.suffix.lower() == ".zip":
        raise ValueError("Fixes work on one table at a time. Extract the zip and add the file you want to fix.")
    result = datasentry.fix(main, target=_none(target), include_suspected=bool(include_suspected))
    suffix = source.suffix.lower() if source.suffix.lower() in WRITABLE else ".csv"
    out = DATA / "out" / f"{source.stem}_clean{suffix}"
    write_table(result.df, out)
    return json.dumps({
        "file": str(out),
        "file_name": out.name,
        "script": result.script(out.name),
        "script_name": f"clean_{source.stem}.py",
        "actions": [
            {"title": a.title, "confidence": a.confidence.value, "changed": a.changed} for a in result.actions
        ],
        "needs_review": [i.title for i in result.needs_review],
        "before": round(result.before.score, 1) if result.before else None,
        "after": round(result.after.score, 1) if result.after else None,
    })


def remove(path: str) -> None:
    """Delete a file from the in-memory file system."""
    p = Path(path)
    if p.is_file() and (DATA in p.parents or SAMPLES in p.parents):
        p.unlink()
