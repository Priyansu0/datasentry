"""PyTorch integration: inspect ``torch.utils.data.Dataset`` objects before training.

Works with any map-style dataset whose items are ``(input, label)`` tuples,
``{"image"/"input"/"x": ..., "label"/"target"/"y": ...}`` dicts, or bare inputs.
PyTorch itself is optional: tensors are recognised by duck typing, so NumPy
datasets work too.

    from datasentry.integrations.pytorch import inspect_torch_dataset, check_before_training

    report = inspect_torch_dataset(train_ds, max_samples=5000)
    check_before_training(train_ds, min_score=80)   # raises QualityGateError
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from .._utils import pct, plural
from ..config import resolve_config
from ..core.inspector import _finalise, _now
from ..core.profiler import profile_split
from ..detectors.base import Detector
from ..detectors.imbalance import label_issues
from ..models import Category, Confidence, Issue, Report, Severity

INPUT_KEYS = ("image", "images", "input", "inputs", "x", "data", "features", "pixel_values", "input_ids")
LABEL_KEYS = ("label", "labels", "target", "targets", "y", "class", "class_id")


def _to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):  # torch.Tensor
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        with contextlib.suppress(Exception):
            value = value.numpy()
    try:
        arr = np.asarray(value)
    except Exception:  # noqa: BLE001
        return None
    return arr if arr.dtype != object else None


def _label(value: Any) -> Any:
    if value is None:
        return None
    arr = _to_numpy(value)
    if arr is not None and arr.size == 1:
        return arr.reshape(-1)[0].item()
    if arr is not None:
        return f"array{tuple(arr.shape)}"  # multi-label / segmentation target
    return str(value)


def _split_item(item: Any) -> tuple[Any, Any]:
    if isinstance(item, dict):
        x = next((item[k] for k in INPUT_KEYS if k in item), None)
        y = next((item[k] for k in LABEL_KEYS if k in item), None)
        if x is None:
            x = next((v for k, v in item.items() if k not in LABEL_KEYS), None)
        return x, y
    if isinstance(item, (tuple, list)):
        if len(item) >= 2:
            return item[0], item[1]
        return (item[0] if item else None), None
    return item, None


class _TorchChecks(Detector):
    name = "pytorch"
    scope = "torch"

    def run(self, ctx: Any) -> list[Issue]:  # pragma: no cover - not used through registry
        return []


def inspect_torch_dataset(
    dataset: Any,
    *,
    max_samples: int = 10_000,
    name: str | None = None,
    class_names: list[str] | None = None,
    config: Any = None,
    seed: int = 0,
) -> Report:
    """Inspect a map-style PyTorch (or NumPy) dataset.

    Samples up to ``max_samples`` items at random, then checks for loading
    errors, NaN/Inf values, inconsistent shapes and dtypes, duplicate samples,
    inconsistent value ranges, and label balance.
    """
    started = time.perf_counter()
    cfg = resolve_config(config)
    det = _TorchChecks()
    if hasattr(dataset, "dataset") and hasattr(dataset, "batch_size"):  # a DataLoader
        dataset = dataset.dataset
    try:
        n_total = len(dataset)
    except TypeError as exc:
        raise TypeError("inspect_torch_dataset needs a map-style dataset with __len__ and __getitem__") from exc
    rng = np.random.default_rng(seed)
    indices = np.arange(n_total) if n_total <= max_samples else np.sort(rng.choice(n_total, max_samples, replace=False))

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    hashes: Counter = Counter()
    shapes: Counter = Counter()
    dtypes: Counter = Counter()
    for idx in indices:
        idx = int(idx)
        try:
            item = dataset[idx]
        except Exception as exc:  # noqa: BLE001
            failures.append(f"index {idx}: {type(exc).__name__}: {exc}")
            continue
        x, y = _split_item(item)
        arr = _to_numpy(x)
        label = _label(y)
        if class_names and isinstance(label, (int, np.integer)) and 0 <= label < len(class_names):
            label = class_names[label]
        row: dict[str, Any] = {"index": idx, "label": label}
        if arr is not None and arr.size:
            numeric = arr.astype(float, copy=False) if np.issubdtype(arr.dtype, np.number) or arr.dtype == bool else None
            shapes[tuple(arr.shape)] += 1
            dtypes[str(arr.dtype)] += 1
            h = hashlib.md5(np.ascontiguousarray(arr).tobytes(), usedforsecurity=False).hexdigest()
            hashes[h] += 1
            row["hash"] = h
            if numeric is not None:
                finite = np.isfinite(numeric)
                row.update(
                    n_nan=int(np.isnan(numeric).sum()), n_inf=int(np.isinf(numeric).sum()),
                    min=float(numeric[finite].min()) if finite.any() else np.nan,
                    max=float(numeric[finite].max()) if finite.any() else np.nan,
                    mean=float(numeric[finite].mean()) if finite.any() else np.nan,
                    std=float(numeric[finite].std()) if finite.any() else np.nan,
                    numel=int(arr.size),
                )
        rows.append(row)

    sampled = len(indices)
    issues: list[Issue] = []
    if failures:
        issues.append(det.issue(
            "torch.load_errors", f"{plural(len(failures), 'sample')} failed to load",
            severity=Severity.CRITICAL, category=Category.VALIDITY,
            description=f"__getitem__ raised an exception for {len(failures):,} of {sampled:,} sampled indices.",
            why="A single failing sample crashes the DataLoader in the middle of an epoch.",
            suggestion="Fix or filter the failing items (often corrupt files or missing paths).",
            affected_rows=len(failures), affected_fraction=len(failures) / max(sampled, 1),
            examples=failures[:10],
        ))
    df = pd.DataFrame(rows)
    if "n_nan" in df:
        bad = df[(df["n_nan"] > 0) | (df["n_inf"] > 0)]
        if len(bad):
            issues.append(det.issue(
                "torch.non_finite", f"{plural(len(bad), 'sample')} {'contains' if len(bad) == 1 else 'contain'} NaN or Inf",
                severity=Severity.CRITICAL, category=Category.VALIDITY,
                description=f"{len(bad):,} sampled inputs contain non-finite values "
                f"({int(bad['n_nan'].sum()):,} NaN, {int(bad['n_inf'].sum()):,} Inf).",
                why="One NaN in a batch turns the loss into NaN and corrupts the weights for the rest of training.",
                suggestion="Find the source (division by zero, log of 0, missing pixels) or replace with torch.nan_to_num.",
                fix_code="x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)",
                affected_rows=len(bad), affected_fraction=len(bad) / len(df),
                examples=[f"index {i}" for i in bad["index"].head(10)],
            ))
    if len(shapes) > 1:
        main_shape, main_count = shapes.most_common(1)[0]
        issues.append(det.issue(
            "torch.inconsistent_shapes", f"Inputs come in {len(shapes)} different shapes",
            severity=Severity.WARNING, category=Category.CONSISTENCY,
            description=f"Most inputs have shape {main_shape} ({pct(main_count / sum(shapes.values()))}); "
            "others: " + ", ".join(f"{s} ×{c}" for s, c in shapes.most_common()[1:5]) + ".",
            why="The default collate function cannot stack tensors of different shapes into a batch.",
            suggestion="Resize/pad inputs in the transform, or use a custom collate_fn.",
            details={str(k): v for k, v in shapes.items()},
        ))
    if len(dtypes) > 1:
        issues.append(det.issue(
            "torch.mixed_dtypes", "Inputs use different dtypes",
            severity=Severity.WARNING, category=Category.CONSISTENCY,
            description="dtypes: " + ", ".join(f"{d} ×{c}" for d, c in dtypes.most_common()) + ".",
            why="Mixed dtypes cause silent upcasting or collate errors, and uint8 vs float inputs differ in scale.",
            suggestion="Convert all inputs to one dtype in the transform.",
        ))
    if "max" in df and df["max"].notna().any():
        maxima = df["max"].dropna()
        small = int((maxima <= 1.0).sum())
        large = int((maxima > 2.0).sum())
        if small and large and min(small, large) / len(maxima) >= 0.01:
            issues.append(det.issue(
                "torch.inconsistent_scale", "Inputs are scaled inconsistently",
                severity=Severity.WARNING, category=Category.CONSISTENCY, confidence=Confidence.SUSPECTED,
                description=f"{small:,} samples have values in [0, 1] while {large:,} have values above 2 "
                "(e.g. 0-255 pixels).",
                why="Mixing normalised and raw inputs means the model sees two different distributions.",
                suggestion="Apply the same normalisation (e.g. ToTensor + Normalize) to every sample.",
            ))
        flat = df[(df["std"] == 0)]
        if len(flat):
            issues.append(det.issue(
                "torch.constant_inputs", f"{plural(len(flat), 'sample')} {'is' if len(flat) == 1 else 'are'} constant",
                severity=Severity.WARNING, category=Category.VALIDITY, confidence=Confidence.SUSPECTED,
                description=f"{len(flat):,} inputs have zero variance (every value identical).",
                why="Blank inputs are usually loading failures and carry no information.",
                suggestion="Check how these samples are produced.",
                affected_rows=len(flat), affected_fraction=len(flat) / len(df),
                examples=[f"index {i}" for i in flat["index"].head(10)],
            ))
    dup_extra = sum(c - 1 for c in hashes.values() if c > 1)
    if dup_extra:
        issues.append(det.issue(
            "torch.duplicates", f"{plural(dup_extra, 'duplicate sample')}",
            severity=Severity.WARNING, category=Category.UNIQUENESS,
            description=f"{dup_extra:,} sampled inputs are exact copies of another sampled input.",
            why="Duplicates over-weight some examples and leak across splits if the dataset is split later.",
            suggestion="Deduplicate the underlying data.",
            affected_rows=dup_extra, affected_fraction=dup_extra / max(len(df), 1),
        ))
    if "label" in df and df["label"].notna().any():
        labels = df["label"].dropna()
        if labels.nunique() <= 1000 and not str(labels.iloc[0]).startswith("array"):
            issues.extend(label_issues(det, labels.astype(str).value_counts().to_dict(), cfg.thresholds,
                                       target_name="label distribution", unit="samples"))

    profile_frame = df.drop(columns=[c for c in ("hash", "index") if c in df.columns])
    notes = [f"Sampled {sampled:,} of {n_total:,} items." if sampled < n_total else f"Inspected all {n_total:,} items."]
    report = Report(
        datasentry_version=__version__, created_at=_now(),
        name=name or type(dataset).__name__, source=f"<{type(dataset).__module__}.{type(dataset).__name__}>",
        kind="torch", target="label" if "label" in df else None,
        splits=[profile_split(profile_frame, "samples")] if len(profile_frame.columns) else [],
        detectors_run=["pytorch"], notes=notes,
    )
    report = _finalise(report, issues, cfg)
    report.duration_seconds = round(time.perf_counter() - started, 3)
    return report


def check_before_training(dataset: Any, *, gate: Any = None, **kwargs: Any) -> Report:
    """Inspect a dataset and raise :class:`~datasentry.QualityGateError` if it fails the gate.

    Keyword arguments matching :class:`~datasentry.GateConfig` (``min_score``,
    ``fail_on``, ...) configure the gate; the rest go to :func:`inspect_torch_dataset`.
    """
    from ..config import GateConfig

    gate_keys = set(GateConfig.model_fields)
    gate_opts = {k: kwargs.pop(k) for k in list(kwargs) if k in gate_keys}
    report = inspect_torch_dataset(dataset, **kwargs)
    return report.check(gate, **gate_opts)
