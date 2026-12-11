"""Glue between the browser page and DataSentry, run inside Pyodide.

Every function takes and returns plain JSON-friendly values. Files live in
Pyodide's in-memory file system, so nothing is ever sent to a server.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import datasentry
from datasentry import demo
from datasentry.io.writer import write_table

DATA = Path("/data")
SAMPLES = Path("/samples")
_state: dict = {}


def _frame(path: str):
    dataset = datasentry.load(path)
    frames = list(dataset.splits.values())
    return frames[0]


def _issue(i) -> dict:
    return {
        "code": i.code,
        "title": i.title,
        "severity": i.severity.value,
        "confidence": i.confidence.value,
        "category": i.category.value,
        "description": i.description,
        "why": i.why_it_matters,
        "suggestion": i.suggestion,
        "columns": i.columns,
        "split": i.split,
        "rows": i.affected_rows,
    }


def make_sample(name: str) -> list[str]:
    """Write one of the built-in sample datasets and return its file paths."""
    SAMPLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    if name == "customers":
        path = SAMPLES / "customers.csv"
        demo.messy_customers(rng).to_csv(path, index=False)
        return [str(path)]
    if name == "tickets":
        path = SAMPLES / "support_tickets.csv"
        demo.support_tickets(rng).to_csv(path, index=False)
        return [str(path)]
    if name == "flowers":
        path = SAMPLES / "flowers_noisy.csv"
        demo.noisy_flowers(rng).to_csv(path, index=False)
        return [str(path)]
    if name == "loans":
        demo.leaky_loans(rng, SAMPLES)
        return [str(SAMPLES / "loans" / "train.csv"), str(SAMPLES / "loans" / "test.csv")]
    raise ValueError(f"Unknown sample '{name}'")


def inspect(main: str, test: str | None = None, target: str | None = None) -> str:
    """Inspect ``main`` (and ``test`` as a held-out split) and return a JSON summary."""
    # Pyodide passes JavaScript null as a JsNull object, not None.
    test = test or None
    target = target or None
    name = Path(main).name
    if test:
        source = {"train": _frame(main), "test": _frame(test)}
        name = f"{name} + {Path(test).name}"
    else:
        source = main
    report = datasentry.inspect(source, target=target, name=name)
    _state.update(report=report, main=main, test=test, target=report.target)
    columns = [c.name for c in report.splits[0].column_profiles] if report.splits else []
    splits = [
        {"name": s.name, "rows": s.rows, "columns": s.columns} for s in report.splits
    ]
    return json.dumps({
        "name": report.name,
        "score": round(report.score, 1),
        "grade": report.grade,
        "target": report.target,
        "target_inferred": report.target_inferred,
        "columns": columns,
        "splits": splits,
        "notes": report.notes,
        "duration": round(report.duration_seconds, 2),
        "issues": [_issue(i) for i in report.issues],
        "can_fix": test is None,
    })


def report_html() -> str:
    """The full HTML report for the last inspection, self-contained (charts included)."""
    return _state["report"].to_html(offline=True)


def fix(include_suspected: bool = False) -> str:
    """Apply the safe fixes to the last inspected file and return the result as JSON."""
    main = _state["main"]
    result = datasentry.fix(main, target=_state.get("target"), include_suspected=include_suspected)
    source = Path(main)
    suffix = source.suffix.lower()
    if suffix not in {".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet"}:
        suffix = ".csv"
    out = DATA / "out" / f"{source.stem}_clean{suffix}"
    write_table(result.df, out)
    script_name = f"clean_{source.stem}.py"
    script = result.script(out.name)
    return json.dumps({
        "file": str(out),
        "file_name": out.name,
        "script": script,
        "script_name": script_name,
        "actions": [
            {"title": a.title, "confidence": a.confidence.value, "changed": a.changed} for a in result.actions
        ],
        "needs_review": [i.title for i in result.needs_review],
        "before": round(result.before.score, 1) if result.before else None,
        "after": round(result.after.score, 1) if result.after else None,
    })
