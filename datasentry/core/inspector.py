"""The inspection pipeline: load → profile → run detectors → score."""

from __future__ import annotations

import datetime as dt
import os
import time
from typing import TYPE_CHECKING, Any

import pandas as pd

from .. import __version__
from .. import detectors as _builtin_detectors  # noqa: F401  (registers detectors)
from .._utils import human_bytes
from ..config import Config, resolve_config
from ..detectors.base import DatasetContext, FilesContext, ImageContext, SplitContext, get_detectors
from ..errors import ConfigError
from ..io.loader import FileDataset, ImageDataset, TabularDataset, load
from ..io.positions import row_positions
from ..models import (
    FilesProfile,
    FileTypeStats,
    Issue,
    Report,
    Severity,
    SkippedDetector,
    SplitProfile,
)
from .images import image_profile, scan_images
from .profiler import looks_like_id_name, profile_split
from .scoring import score_issues

if TYPE_CHECKING:
    from ..baseline import Baseline

TARGET_NAMES = (
    "target", "label", "labels", "class", "y", "outcome", "is_fraud", "fraud", "churn", "churned",
    "survived", "default", "defaulted", "is_default", "converted", "diagnosis", "species",
)


def infer_target(df: pd.DataFrame) -> str | None:
    lowered = {str(c).lower(): str(c) for c in df.columns}
    for name in TARGET_NAMES:
        if name in lowered:
            return lowered[name]
    return None


def infer_id_columns(splits: dict[str, pd.DataFrame], profiles: dict[str, SplitProfile], target: str | None) -> list[str]:
    ids: list[str] = []
    first = next(iter(profiles.values()))
    for col in first.column_profiles:
        if col.name == target or col.name.lower().startswith("unnamed:"):
            continue
        if col.kind == "id" or (looks_like_id_name(col.name) and col.unique_fraction > 0.3):
            ids.append(col.name)
    return ids


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _run(detector, ctx, issues: list[Issue], skipped: list[SkippedDetector], ran: list[str], split: str | None) -> None:  # noqa: ANN001
    reason = detector.skip_reason(ctx)
    if reason:
        if not any(s.detector == detector.name for s in skipped):
            skipped.append(SkippedDetector(detector=detector.name, reason=reason))
        return
    try:
        found = detector.run(ctx)
    except Exception as exc:  # noqa: BLE001 - one broken check must not sink the report
        if os.environ.get("DATASENTRY_DEBUG"):
            raise
        skipped.append(SkippedDetector(
            detector=detector.name,
            reason=f"failed with {type(exc).__name__}: {exc}" + (f" (split '{split}')" if split else ""),
        ))
        return
    for issue in found:
        if split and issue.split is None:
            issue.split = split
    issues.extend(found)
    if detector.name not in ran:
        ran.append(detector.name)


def _locate_examples(issues: list[Issue], dataset: TabularDataset) -> None:
    """Add the file line or sheet row of each example row, where it can be known for certain.

    Only rows that still carry pandas' original 0, 1, 2, ... labels from reading a file can be
    mapped back; DataFrames passed in directly keep just their index.
    """
    if not dataset.files:
        return
    only = next(iter(dataset.splits)) if len(dataset.splits) == 1 else None
    positions: dict[str, list[int] | None] = {}
    for issue in issues:
        if not issue.examples_are_rows or not issue.examples:
            continue
        key = issue.split or only
        source, df = dataset.files.get(key or ""), dataset.splits.get(key or "")
        if source is None or df is None or key is None:
            continue
        if key not in positions:
            index = df.index
            original = isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1
            positions[key] = row_positions(source, len(df)) if original else None
        found = positions[key]
        if found is None:
            continue
        issue.example_locations = [
            source.describe(found[e]) if isinstance(e, int) and not isinstance(e, bool) and 0 <= e < len(found)
            else None
            for e in issue.examples
        ]


def _files_profile(files: list) -> FilesProfile:
    sizes = sorted(f.bytes for f in files)
    types: dict[str, FileTypeStats] = {}
    for f in files:
        ext = f.extension or "(none)"
        t = types.setdefault(ext, FileTypeStats(files=0, bytes=0))
        t.files += 1
        t.bytes += f.bytes
    return FilesProfile(
        total_files=len(files), total_bytes=sum(sizes), min_bytes=sizes[0], max_bytes=sizes[-1],
        median_bytes=sizes[len(sizes) // 2],
        types=dict(sorted(types.items(), key=lambda kv: (-kv[1].files, kv[0]))),
    )


def _check_files(dataset: TabularDataset | ImageDataset | FileDataset, cfg: Config, issues: list[Issue],
                 skipped: list[SkippedDetector], ran: list[str], notes: list[str]) -> FilesProfile | None:
    """Run the file size, name and type checks on datasets made of several files."""
    files = dataset.data_files
    if len(files) < 2 and not isinstance(dataset, FileDataset):
        return None
    ctx = FilesContext(dataset=dataset, files=files, config=cfg, root=dataset.files_root,
                       store=getattr(dataset, "store", None))
    for detector in get_detectors("files", cfg.disable):
        _run(detector, ctx, issues, skipped, ran, None)
    profile = _files_profile(files)
    if not isinstance(dataset, FileDataset):  # a files report shows these numbers at the top
        notes.append(f"{profile.total_files:,} data files, {human_bytes(profile.total_bytes)} in total; sizes from "
                 f"{human_bytes(profile.min_bytes)} to {human_bytes(profile.max_bytes)}.")
    return profile


def _inspect_files(dataset: FileDataset, cfg: Config) -> Report:
    issues: list[Issue] = []
    skipped: list[SkippedDetector] = []
    ran: list[str] = []
    notes = list(dataset.notes)
    profile = _check_files(dataset, cfg, issues, skipped, ran, notes)
    report = Report(
        datasentry_version=__version__, created_at=_now(), name=dataset.name, source=dataset.source,
        kind="files", files_profile=profile, detectors_run=ran, skipped_detectors=skipped, notes=notes,
    )
    return _finalise(report, issues, cfg)


def _finalise(report: Report, issues: list[Issue], config: Config) -> Report:
    kept, ignored = [], 0
    for issue in issues:
        if any(issue.matches(p) for p in config.ignore):
            ignored += 1
        else:
            kept.append(issue)
    kept.sort(key=lambda i: (-i.severity.rank, i.confidence != "confirmed", i.category.value, i.title))
    report.issues = kept
    report.ignored_issues = ignored
    if config.redact:
        from .redact import redact_report

        redact_report(report)
    report.score, report.grade, report.category_scores, report.score_breakdown = score_issues(kept)
    report.gate = config.gate.model_dump(mode="json")
    return report


def inspect(
    source: Any,
    *,
    target: str | None = None,
    config: Config | dict | str | None = None,
    name: str | None = None,
    sample_rows: int | None = None,
    **options: Any,
) -> Report:
    """Inspect a dataset and return a :class:`~datasentry.models.Report`.

    Args:
        source: path to a file or folder, a pandas/polars DataFrame, or a dict of
            split name → DataFrame (e.g. ``{"train": train_df, "test": test_df}``).
        target: name of the label column. Inferred from common names when omitted.
        config: a :class:`Config`, a dict, or a path to a ``datasentry.toml``.
        name: display name for the report.
        sample_rows: only read the first N rows of each file.
        **options: any other :class:`Config` field, e.g. ``ignore=["outliers.*"]``.
    """
    started = time.perf_counter()
    cfg = resolve_config(config, source)
    unknown = set(options) - set(Config.model_fields)
    if unknown:
        raise ConfigError(f"Unknown option(s): {', '.join(sorted(unknown))}")
    cfg = cfg.merged(target=target, sample_rows=sample_rows, **options)
    dataset = load(source, name=name, sample_rows=cfg.sample_rows)

    if isinstance(dataset, ImageDataset):
        report = _inspect_images(dataset, cfg)
    elif isinstance(dataset, FileDataset):
        report = _inspect_files(dataset, cfg)
    else:
        report = _inspect_tabular(dataset, cfg)
    report.duration_seconds = round(time.perf_counter() - started, 3)
    return report


def _resolve_baseline(value: Any) -> Baseline:
    from ..baseline import Baseline

    if isinstance(value, Baseline):
        return value
    if isinstance(value, dict):
        return Baseline.model_validate(value)
    return Baseline.load(value)


def _inspect_tabular(dataset: TabularDataset, cfg: Config) -> Report:
    splits = {
        k: df.drop(columns=[c for c in cfg.ignore_columns if c in df.columns])
        for k, df in dataset.splits.items()
    }
    # Detectors report row labels as examples; they must be unique to be meaningful.
    splits = {k: df if df.index.is_unique else df.reset_index(drop=True) for k, df in splits.items()}
    dataset.splits = splits
    first = next(iter(splits.values()))
    target, inferred = cfg.target, False
    if target is None:
        target = infer_target(first)
        inferred = target is not None
    elif target not in first.columns:
        raise ConfigError(
            f"Target column '{target}' not found.",
            hint="Available columns: " + ", ".join(map(str, first.columns[:30])),
        )

    profiles = {k: profile_split(df, k) for k, df in splits.items()}
    id_columns = list(dict.fromkeys(cfg.id_columns + infer_id_columns(splits, profiles, target)))

    issues: list[Issue] = []
    skipped: list[SkippedDetector] = []
    ran: list[str] = []
    multi = len(splits) > 1
    for detector in get_detectors("split", cfg.disable):
        for split_name, df in splits.items():
            ctx = SplitContext(
                df=df, split=split_name, profile=profiles[split_name],
                target=target if target in df.columns else None,
                config=cfg, dataset=dataset, id_columns=[c for c in id_columns if c in df.columns],
            )
            _run(detector, ctx, issues, skipped, ran, split_name if multi else None)
    dctx = DatasetContext(dataset=dataset, profiles=profiles, target=target, config=cfg, id_columns=id_columns)
    for detector in get_detectors("dataset", cfg.disable):
        _run(detector, dctx, issues, skipped, ran, None)
    if cfg.baseline is not None:
        from ..baseline import check_baseline

        baseline = _resolve_baseline(cfg.baseline)
        for split_name, df in splits.items():
            issues.extend(check_baseline(
                df, baseline, split=split_name if multi else None,
                psi_moderate=cfg.thresholds.drift_psi_moderate,
                psi_significant=cfg.thresholds.drift_psi_significant,
            ))
        ran.append("contract")

    notes = list(dataset.notes)
    files_profile = _check_files(dataset, cfg, issues, skipped, ran, notes)
    if inferred:
        notes.append(f"Target column '{target}' was inferred from its name. Pass --target to override.")
    elif target is None:
        notes.append("No target column was given or recognised, so label checks were skipped. Pass --target.")
    if cfg.sample_rows:
        notes.append(f"Only the first {cfg.sample_rows:,} rows of each file were read.")
    if id_columns:
        notes.append("Treated as identifier columns: " + ", ".join(id_columns) + ".")

    _locate_examples(issues, dataset)
    report = Report(
        datasentry_version=__version__, created_at=_now(), name=dataset.name, source=dataset.source,
        kind="tabular", target=target, target_inferred=inferred, splits=list(profiles.values()),
        files_profile=files_profile, detectors_run=ran, skipped_detectors=skipped, notes=notes,
    )
    return _finalise(report, issues, cfg)


def _inspect_images(dataset: ImageDataset, cfg: Config) -> Report:
    records = scan_images(dataset)
    ctx = ImageContext(dataset=dataset, records=records, config=cfg)
    issues: list[Issue] = []
    skipped: list[SkippedDetector] = []
    ran: list[str] = []
    for detector in get_detectors("image", cfg.disable):
        _run(detector, ctx, issues, skipped, ran, None)
    notes = list(dataset.notes)
    files_profile = _check_files(dataset, cfg, issues, skipped, ran, notes)
    labels = {r.label for r in records if r.label}
    report = Report(
        datasentry_version=__version__, created_at=_now(), name=dataset.name, source=dataset.source,
        kind="image", target="class folder" if labels else None,
        image_profile=image_profile(records), files_profile=files_profile,
        detectors_run=ran, skipped_detectors=skipped, notes=notes,
    )
    return _finalise(report, issues, cfg)


def severity_counts(report: Report) -> dict[str, int]:
    return {s.value: sum(1 for i in report.issues if i.severity == s) for s in Severity}
