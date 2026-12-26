"""Data contracts: describe data you trust, then check new data against it.

A baseline records each column's type, missing rate, value range, categories
and distribution. Checking a new batch against it catches the failures that
break models in production: a column disappears or changes type, values fall
outside the range seen in training, new categories appear, or the distribution
drifts.

    baseline = datasentry.create_baseline("train.csv")
    baseline.save("datasentry.baseline.json")

    report = datasentry.inspect("todays_batch.csv", baseline="datasentry.baseline.json")
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import __version__
from ._utils import agree, num, pct, plural
from .core.stats import drift_level, psi_from_counts
from .errors import ConfigError, DatasetNotFoundError
from .models import Category, Confidence, Issue, Severity

SCHEMA_VERSION = "1"
MAX_CATEGORIES = 50


def dtype_family(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "string"


class ColumnBaseline(BaseModel):
    name: str
    family: str = Field(description="number, string, boolean or datetime")
    kind: str
    missing_fraction: float
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    bin_edges: list[float] | None = Field(None, description="Decile edges for drift checks.")
    bin_fractions: list[float] | None = None
    categories: dict[str, float] | None = Field(None, description="Share of each category (low-cardinality columns).")


class Baseline(BaseModel):
    """A snapshot of what good data looks like."""

    schema_version: str = SCHEMA_VERSION
    datasentry_version: str = __version__
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    name: str
    source: str
    rows: int
    target: str | None = None
    columns: list[ColumnBaseline]

    def column(self, name: str) -> ColumnBaseline | None:
        return next((c for c in self.columns if c.name == name), None)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Baseline:
        path = Path(path)
        if not path.exists():
            raise DatasetNotFoundError(f"Baseline not found: {path}",
                                       hint="Create one with: datasentry baseline DATA -o baseline.json")
        try:
            return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"{path} is not a DataSentry baseline: {exc}") from exc


def create_baseline(source: Any, *, target: str | None = None, name: str | None = None) -> Baseline:
    """Record the schema and distributions of ``source`` (a path or DataFrame)."""
    from .core.inspector import infer_target
    from .core.profiler import infer_kind
    from .io.loader import TabularDataset, load

    dataset = load(source, name=name)
    if not isinstance(dataset, TabularDataset):
        raise ConfigError("Baselines describe tables; image folders and other files are not supported.")
    df = dataset.splits.get("train", next(iter(dataset.splits.values())))
    columns = []
    for col in map(str, df.columns):
        s = df[col]
        family = dtype_family(s)
        cb = ColumnBaseline(
            name=col, family=family, kind=infer_kind(s, col), missing_fraction=float(s.isna().mean()),
        )
        if family == "number":
            v = s.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            if len(v):
                cb.min, cb.max, cb.mean = float(v.min()), float(v.max()), float(v.mean())
                edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
                if len(edges) > 2:
                    counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
                    cb.bin_edges = [float(e) for e in edges]
                    cb.bin_fractions = [float(c) for c in counts / counts.sum()]
        if family in ("string", "boolean") or (family == "number" and s.nunique() <= 20):
            counts = s.dropna().astype(str).value_counts(normalize=True)
            if 0 < len(counts) <= MAX_CATEGORIES:
                cb.categories = {str(k): float(v) for k, v in counts.items()}
        columns.append(cb)
    return Baseline(
        name=dataset.name, source=dataset.source, rows=len(df),
        target=target or infer_target(df), columns=columns,
    )


def _issue(code: str, title: str, severity: Severity, description: str, why: str, suggestion: str,
           columns: list[str], **kw: Any) -> Issue:
    return Issue(
        code=code, detector="contract", title=title, severity=severity,
        confidence=kw.pop("confidence", Confidence.CONFIRMED), category=Category.CONSISTENCY,
        description=description, why_it_matters=why, suggestion=suggestion, columns=columns, **kw,
    )


def check_baseline(df: pd.DataFrame, baseline: Baseline, *, split: str | None = None,
                   psi_moderate: float = 0.10, psi_significant: float = 0.25) -> list[Issue]:
    """Compare ``df`` with ``baseline`` and return contract violations."""
    issues: list[Issue] = []
    n = len(df)
    names = {str(c) for c in df.columns}
    missing = [c.name for c in baseline.columns if c.name not in names]
    if missing:
        issues.append(_issue(
            "contract.missing_column",
            f"{plural(len(missing), 'expected column')} {agree(len(missing), 'is', 'are')} missing",
            Severity.CRITICAL,
            f"The baseline has {', '.join(map(repr, missing))}, but this data does not.",
            "A model or pipeline that expects these columns will fail or silently fill in defaults.",
            "Restore the columns upstream, or create a new baseline if the change is intended.",
            missing, split=split,
        ))
    new = [c for c in map(str, df.columns) if baseline.column(c) is None]
    if new:
        issues.append(_issue(
            "contract.new_column", f"{plural(len(new), 'column')} not in the baseline",
            Severity.INFO, f"New: {', '.join(map(repr, new))}.",
            "New columns are usually harmless but can signal an upstream schema change.",
            "Create a new baseline once the change is confirmed.", new, split=split,
        ))
    drifted: list[tuple[str, float]] = []
    for cb in baseline.columns:
        if cb.name not in names:
            continue
        s = df[cb.name]
        family = dtype_family(s)
        if family != cb.family and s.notna().any():
            issues.append(_issue(
                "contract.type_changed", f"Column '{cb.name}' changed type ({cb.family} → {family})",
                Severity.CRITICAL,
                f"'{cb.name}' held {cb.family} values in the baseline and now holds {family} values.",
                "Type changes break feature pipelines, or make them coerce values to missing silently.",
                "Find the upstream change (a new export format, a stray text value) and fix it.",
                [cb.name], split=split,
            ))
            continue
        miss = float(s.isna().mean()) if n else 0.0
        if miss > cb.missing_fraction + max(0.05, cb.missing_fraction):
            issues.append(_issue(
                "contract.missing_increase", f"Column '{cb.name}' is {pct(miss)} missing (baseline {pct(cb.missing_fraction)})",
                Severity.WARNING,
                f"Missing values in '{cb.name}' rose from {pct(cb.missing_fraction)} to {pct(miss)}.",
                "A sudden rise in missing values usually means a broken join, sensor or export.",
                "Check the source of this column.", [cb.name], split=split,
                affected_rows=int(s.isna().sum()), affected_fraction=miss,
            ))
        if family == "number" and cb.min is not None and cb.max is not None:
            v = s.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            margin = 0.1 * ((cb.max - cb.min) or abs(cb.max) or 1.0)
            out = v[(v < cb.min - margin) | (v > cb.max + margin)]
            if len(out):
                share = len(out) / max(1, len(v))
                issues.append(_issue(
                    "contract.out_of_range",
                    f"{plural(len(out), 'value')} in '{cb.name}' {agree(len(out), 'is', 'are')} outside the baseline range",
                    Severity.WARNING if share >= 0.005 else Severity.INFO,
                    f"The baseline range is {num(cb.min)} to {num(cb.max)}; this data has values from "
                    f"{num(v.min())} to {num(v.max())}.",
                    "Models extrapolate badly outside the range they were trained on, and out-of-range "
                    "values often mean a unit change (cents vs euros, Celsius vs Fahrenheit).",
                    "Check for a unit or scale change upstream.", [cb.name], split=split,
                    affected_rows=len(out), affected_fraction=len(out) / n,
                    examples=[float(x) for x in out.head(5)],
                ))
            if cb.bin_edges and cb.bin_fractions and len(v):
                counts, _ = np.histogram(np.clip(v, cb.bin_edges[0], cb.bin_edges[-1]), bins=cb.bin_edges)
                drifted.append((cb.name, psi_from_counts(np.asarray(cb.bin_fractions), counts)))
        if cb.categories and family != "number":
            values = s.dropna().astype(str)
            unseen = values[~values.isin(cb.categories)]
            if len(unseen):
                share = len(unseen) / max(1, len(values))
                top = unseen.value_counts().index[:5].tolist()
                issues.append(_issue(
                    "contract.unseen_categories", f"'{cb.name}' has categories not in the baseline",
                    Severity.WARNING if share >= 0.01 else Severity.INFO,
                    f"{plural(len(unseen), 'value')} ({pct(share)}) use categories the baseline never saw, "
                    f"e.g. {', '.join(map(repr, top))}.",
                    "Encoders either crash on unseen categories or map them all to one 'unknown' bucket.",
                    "Decide how to handle the new categories, then update the baseline.",
                    [cb.name], split=split, affected_rows=len(unseen), affected_fraction=len(unseen) / n,
                    examples=top,
                ))
        if cb.categories and not cb.bin_edges and len(s.dropna()):
            cats = list(cb.categories)
            observed = s.dropna().astype(str).value_counts()
            expected = np.array([cb.categories[c] for c in cats] + [0.0])
            actual = np.array([observed.get(c, 0) for c in cats] + [observed[~observed.index.isin(cats)].sum()])
            drifted.append((cb.name, psi_from_counts(expected, actual)))
    for col, psi in sorted(drifted, key=lambda x: -x[1]):
        level = drift_level(psi, psi_moderate, psi_significant)
        if level == "none":
            continue
        issues.append(_issue(
            "contract.drift", f"'{col}' has drifted from the baseline ({level})",
            Severity.WARNING if level == "significant" else Severity.INFO,
            f"The distribution of '{col}' moved away from the baseline (PSI {psi:.2f}; "
            f"0.10 is moderate and 0.25 significant drift).",
            "Models assume new data looks like the training data. When it drifts, accuracy drops "
            "without any error being raised.",
            "Check whether the change is real (seasonality, a new market) or a data bug. "
            "If real, plan to retrain.",
            [col], split=split, details={"psi": round(psi, 4), "level": level},
            confidence=Confidence.SUSPECTED,
        ))
    return issues
