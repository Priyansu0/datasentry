"""Compare two versions of a dataset: schema, distributions, labels and quality."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from ._utils import col_list, compact, num, pct, plural
from .config import Config, resolve_config
from .core.images import scan_images
from .core.inspector import _now, inspect
from .core.profiler import infer_kind
from .core.stats import categorical_psi, drift_level, ks_2samp, numeric_psi
from .errors import DataSentryError
from .io.loader import ImageDataset, TabularDataset, load
from .models import Change, ColumnDrift, ComparisonReport, Report, Severity


def _distribution(old: pd.Series, new: pd.Series, kind: str, bins: int = 10) -> tuple[dict, dict]:
    if kind == "numeric":
        o = old.dropna().astype(float)
        n = new.dropna().astype(float)
        o, n = o[np.isfinite(o)], n[np.isfinite(n)]
        if o.empty or n.empty:
            return {}, {}
        edges = np.unique(np.quantile(np.concatenate([o, n]), np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            return {}, {}
        labels = [f"{compact(a)}–{compact(b)}" for a, b in zip(edges[:-1], edges[1:], strict=False)]
        oc = np.histogram(o, edges)[0]
        nc = np.histogram(n, edges)[0]
        return (
            {"labels": labels, "share": (oc / max(oc.sum(), 1)).tolist()},
            {"labels": labels, "share": (nc / max(nc.sum(), 1)).tolist()},
        )
    oc = old.dropna().astype(str).value_counts(normalize=True)
    nc = new.dropna().astype(str).value_counts(normalize=True)
    labels = list(dict.fromkeys(list(oc.index[:8]) + list(nc.index[:8])))[:12]
    return (
        {"labels": labels, "share": [float(oc.get(x, 0)) for x in labels]},
        {"labels": labels, "share": [float(nc.get(x, 0)) for x in labels]},
    )


def column_drift(old: pd.DataFrame, new: pd.DataFrame, cfg: Config) -> list[ColumnDrift]:
    t = cfg.thresholds
    out = []
    for col in [c for c in old.columns if c in new.columns]:
        kind = infer_kind(old[col], col)
        new_kind = infer_kind(new[col], col)
        if kind in ("id", "text", "empty") or new_kind == "empty":
            continue
        d = ColumnDrift(
            column=col, kind=kind, drift="none",
            missing_old=float(old[col].isna().mean()) if len(old) else 0.0,
            missing_new=float(new[col].isna().mean()) if len(new) else 0.0,
        )
        numeric = kind == "numeric" and pd.api.types.is_numeric_dtype(old[col]) and pd.api.types.is_numeric_dtype(new[col])
        if numeric:
            d.psi = round(numeric_psi(old[col], new[col]), 4)
            d.ks_statistic, d.ks_pvalue = ks_2samp(old[col], new[col])
            d.mean_old = float(old[col].mean()) if old[col].notna().any() else None
            d.mean_new = float(new[col].mean()) if new[col].notna().any() else None
            dist_kind = "numeric"
        else:
            d.psi = round(categorical_psi(old[col], new[col]), 4)
            o = set(old[col].dropna().astype(str))
            n = set(new[col].dropna().astype(str))
            if len(o) <= 1000:
                d.new_categories = sorted(n - o)[:50]
                d.removed_categories = sorted(o - n)[:50]
            dist_kind = "categorical"
        d.drift = drift_level(d.psi, t.drift_psi_moderate, t.drift_psi_significant)
        if abs(d.missing_new - d.missing_old) >= 0.1 and d.drift == "none":
            d.drift = "moderate"
        if d.drift != "none":
            d.old_distribution, d.new_distribution = _distribution(old[col], new[col], dist_kind)
        out.append(d)
    order = {"significant": 0, "moderate": 1, "none": 2}
    return sorted(out, key=lambda d: (order[d.drift], -(d.psi or 0)))


def _issue_diff(old: Report, new: Report) -> tuple[list, list]:
    old_keys = {i.key for i in old.issues}
    new_keys = {i.key for i in new.issues}
    return [i for i in new.issues if i.key not in old_keys], [i for i in old.issues if i.key not in new_keys]


def _tabular_changes(cmp: ComparisonReport, old: pd.DataFrame, new: pd.DataFrame) -> None:
    ch = cmp.changes
    if cmp.removed_columns:
        ch.append(Change(
            severity=Severity.CRITICAL, title=f"{plural(len(cmp.removed_columns), 'column')} removed",
            description=f"{col_list(cmp.removed_columns)} no longer exist. Pipelines and models that use them will break.",
        ))
    if cmp.added_columns:
        ch.append(Change(
            severity=Severity.INFO, title=f"{plural(len(cmp.added_columns), 'column')} added",
            description=f"New columns: {col_list(cmp.added_columns)}.",
        ))
    for tc in cmp.type_changes:
        ch.append(Change(
            severity=Severity.WARNING, title=f"Column '{tc['column']}' changed type",
            description=f"'{tc['column']}' was {tc['old']} and is now {tc['new']}.",
        ))
    if cmp.old_rows:
        delta = (cmp.new_rows - cmp.old_rows) / cmp.old_rows
        if abs(delta) >= 0.2:
            ch.append(Change(
                severity=Severity.WARNING if delta < 0 else Severity.INFO,
                title=f"Row count {'dropped' if delta < 0 else 'grew'} by {pct(abs(delta), 0)}",
                description=f"{cmp.old_rows:,} → {cmp.new_rows:,} rows.",
            ))
    for d in cmp.column_drift:
        if d.drift == "none":
            continue
        parts = []
        if d.psi is not None:
            parts.append(f"PSI {d.psi:.2f}")
        if d.mean_old is not None and d.mean_new is not None:
            parts.append(f"mean {num(d.mean_old)} → {num(d.mean_new)}")
        if abs(d.missing_new - d.missing_old) >= 0.01:
            parts.append(f"missing {pct(d.missing_old)} → {pct(d.missing_new)}")
        if d.new_categories:
            parts.append(f"new categories {', '.join(repr(x) for x in d.new_categories[:3])}")
        ch.append(Change(
            severity=Severity.WARNING if d.drift == "significant" else Severity.INFO,
            title=f"'{d.column}' drifted ({d.drift})",
            description="; ".join(parts) + ".",
        ))
    if cmp.label_distribution:
        o = pd.Series(cmp.label_distribution["old"], dtype=float)
        n = pd.Series(cmp.label_distribution["new"], dtype=float)
        idx = o.index.union(n.index)
        o_s, n_s = (o.reindex(idx, fill_value=0) / max(o.sum(), 1)), (n.reindex(idx, fill_value=0) / max(n.sum(), 1))
        moved = (n_s - o_s).abs()
        if len(moved) and moved.max() >= 0.05:
            top = moved.idxmax()
            ch.append(Change(
                severity=Severity.WARNING,
                title=f"Label distribution shifted (class {top!r})",
                description=f"Class {top!r} went from {pct(o_s[top])} to {pct(n_s[top])} of rows.",
            ))
        added = sorted(set(n.index) - set(o.index))
        if added:
            ch.append(Change(
                severity=Severity.WARNING, title=f"{len(added)} new label value(s)",
                description=f"New classes: {col_list(added)}.",
            ))
    _quality_changes(cmp)


def _quality_changes(cmp: ComparisonReport) -> None:
    if cmp.score_delta <= -5:
        cmp.changes.insert(0, Change(
            severity=Severity.CRITICAL if cmp.score_delta <= -15 else Severity.WARNING,
            title=f"Quality score fell {abs(cmp.score_delta):.0f} points",
            description=f"{cmp.old_score:.0f} → {cmp.new_score:.0f}, with {len(cmp.new_issues)} new issue(s).",
        ))
    elif cmp.score_delta >= 5:
        cmp.changes.insert(0, Change(
            severity=Severity.INFO, title=f"Quality score improved {cmp.score_delta:.0f} points",
            description=f"{cmp.old_score:.0f} → {cmp.new_score:.0f}; {len(cmp.resolved_issues)} issue(s) resolved.",
        ))
    for i in cmp.new_issues:
        if i.severity == Severity.CRITICAL:
            cmp.changes.append(Change(severity=Severity.CRITICAL, title=f"New critical issue: {i.title}", description=i.description))
    order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
    cmp.changes.sort(key=lambda c: order[c.severity])


def _image_changes(old: ImageDataset, new: ImageDataset) -> dict[str, Any]:
    o_recs = {r.md5: r for r in scan_images(old) if r.md5}
    n_recs = {r.md5: r for r in scan_images(new) if r.md5}
    relabeled = [
        {"old": o_recs[h].path, "new": n_recs[h].path, "old_label": o_recs[h].label, "new_label": n_recs[h].label}
        for h in set(o_recs) & set(n_recs) if o_recs[h].label != n_recs[h].label
    ]
    return {
        "added": len(set(n_recs) - set(o_recs)),
        "removed": len(set(o_recs) - set(n_recs)),
        "unchanged": len(set(o_recs) & set(n_recs)),
        "relabeled": relabeled[:200],
        "relabeled_count": len(relabeled),
        "old_classes": dict(Counter(r.label or "(unlabeled)" for r in o_recs.values())),
        "new_classes": dict(Counter(r.label or "(unlabeled)" for r in n_recs.values())),
    }


def compare(
    old: Any,
    new: Any,
    *,
    target: str | None = None,
    config: Config | dict | str | None = None,
    old_name: str | None = None,
    new_name: str | None = None,
) -> ComparisonReport:
    """Compare two dataset versions (files, folders or DataFrames).

    Splits are combined before comparing distributions. Returns a
    :class:`~datasentry.models.ComparisonReport`.
    """
    started = time.perf_counter()
    cfg = resolve_config(config, old).merged(target=target)
    old_ds = load(old, name=old_name, sample_rows=cfg.sample_rows)
    new_ds = load(new, name=new_name, sample_rows=cfg.sample_rows)
    if type(old_ds) is not type(new_ds):
        raise DataSentryError("Cannot compare a tabular dataset with an image dataset.")
    if old_ds.name == new_ds.name:
        old_ds.name, new_ds.name = f"{old_ds.name} (old)", f"{new_ds.name} (new)"

    old_report = inspect(old_ds, config=cfg)
    new_report = inspect(new_ds, config=cfg)
    new_issues, resolved = _issue_diff(old_report, new_report)
    cmp = ComparisonReport(
        datasentry_version=__version__, created_at=_now(), kind=old_report.kind,
        old_name=old_ds.name, new_name=new_ds.name, old_source=old_ds.source, new_source=new_ds.source,
        target=old_report.target or new_report.target,
        old_rows=old_report.rows, new_rows=new_report.rows,
        old_score=old_report.score, new_score=new_report.score,
        new_issues=new_issues, resolved_issues=resolved,
    )

    if isinstance(old_ds, TabularDataset) and isinstance(new_ds, TabularDataset):
        o, n = old_ds.combined(), new_ds.combined()
        cmp.added_columns = [c for c in n.columns if c not in o.columns]
        cmp.removed_columns = [c for c in o.columns if c not in n.columns]
        for col in [c for c in o.columns if c in n.columns]:
            ok, nk = infer_kind(o[col], col), infer_kind(n[col], col)
            if ok != nk and "empty" not in (ok, nk) and {ok, nk} != {"id", "numeric"}:
                cmp.type_changes.append({"column": col, "old": ok, "new": nk})
        cmp.column_drift = column_drift(o, n, cfg)
        tgt = cmp.target
        if tgt and tgt in o.columns and tgt in n.columns and o[tgt].nunique() <= 50:
            cmp.label_distribution = {
                "old": {str(k): int(v) for k, v in o[tgt].astype(str).value_counts().items()},
                "new": {str(k): int(v) for k, v in n[tgt].astype(str).value_counts().items()},
            }
        _tabular_changes(cmp, o, n)
    elif isinstance(old_ds, ImageDataset) and isinstance(new_ds, ImageDataset):
        info = _image_changes(old_ds, new_ds)
        cmp.image_changes = info
        cmp.label_distribution = {"old": info["old_classes"], "new": info["new_classes"]}
        if info["relabeled_count"]:
            cmp.changes.append(Change(
                severity=Severity.WARNING, title=f"{info['relabeled_count']} image(s) changed class",
                description="Identical images moved to a different class folder, e.g. "
                + ", ".join(f"{r['old']} → {r['new']}" for r in info["relabeled"][:3]) + ".",
            ))
        cmp.changes.append(Change(
            severity=Severity.INFO, title=f"{info['added']} images added, {info['removed']} removed",
            description=f"{info['unchanged']:,} images are unchanged (by content hash).",
        ))
        added = sorted(set(info["new_classes"]) - set(info["old_classes"]))
        removed = sorted(set(info["old_classes"]) - set(info["new_classes"]))
        if added:
            cmp.changes.append(Change(severity=Severity.WARNING, title=f"New classes: {col_list(added)}",
                                      description="Models trained on the old version cannot predict them."))
        if removed:
            cmp.changes.append(Change(severity=Severity.WARNING, title=f"Removed classes: {col_list(removed)}",
                                      description="These classes have no images in the new version."))
        _quality_changes(cmp)
    cmp.duration_seconds = round(time.perf_counter() - started, 3)
    return cmp
