"""Dataset profiling: column kinds, statistics, histograms and correlations."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .._utils import short_repr
from ..models import ColumnProfile, NumericStats, SplitProfile, TextStats

ID_NAME_HINTS = ("id", "uuid", "guid", "key", "index", "idx")
BOOL_TOKENS = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}
MAX_TOP_VALUES = 10
MAX_HIST_CATEGORIES = 20


def looks_like_id_name(name: str) -> bool:
    """customer_id, CustomerID, userId, uuid, 'Unnamed: 0' ..."""
    stripped = name.strip()
    lowered = stripped.lower()
    if lowered.startswith("unnamed:"):
        return True
    tokens = [t for t in re.split(r"[_\-\s.]+", lowered) if t]
    if not tokens:
        return False
    if lowered in ID_NAME_HINTS or tokens[-1] in ID_NAME_HINTS:
        return True
    return bool(re.search(r"[a-z](Id|ID)$", stripped))


_looks_like_id_name = looks_like_id_name


def _parse_dates(values: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(values, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            return pd.to_datetime(values, errors="coerce")


def infer_kind(series: pd.Series, name: str | None = None) -> str:
    """Classify a column as numeric, categorical, boolean, datetime, text, id or empty."""
    name = str(name if name is not None else series.name)
    non_null = series.dropna()
    n = len(non_null)
    if n == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    try:
        nunique = non_null.nunique()
    except TypeError:  # unhashable cells such as lists or dicts from JSON
        non_null = non_null.astype(str)
        nunique = non_null.nunique()

    if pd.api.types.is_numeric_dtype(series):
        if nunique <= 2 and set(pd.unique(non_null)).issubset({0, 1}):
            return "boolean"
        is_int = pd.api.types.is_integer_dtype(series) or bool(
            np.all(np.mod(non_null.to_numpy(dtype=float), 1) == 0)
        )
        if is_int and nunique == n and n >= 20 and (
            _looks_like_id_name(name) or non_null.is_monotonic_increasing
        ):
            return "id"
        return "numeric"

    as_str = non_null.astype(str)
    if nunique <= 2 and set(as_str.str.strip().str.lower().unique()).issubset(BOOL_TOKENS):
        return "boolean"
    sample = as_str.head(2000)
    # Strings that are dates
    if sample.str.contains(r"\d", regex=True).mean() > 0.9 and sample.str.len().median() >= 6:
        parsed = _parse_dates(sample)
        if parsed.notna().mean() >= 0.9 and pd.to_numeric(sample, errors="coerce").notna().mean() < 0.5:
            return "datetime"
    unique_fraction = nunique / n
    mean_len = sample.str.len().mean()
    if nunique == n and n >= 20 and (_looks_like_id_name(name) or mean_len < 40) and (
        _looks_like_id_name(name) or sample.str.fullmatch(r"[A-Za-z0-9_\-:]+").mean() > 0.95
    ):
        return "id"
    if mean_len > 40 and unique_fraction > 0.5:
        return "text"
    if nunique <= 50 or unique_fraction <= 0.5 or mean_len <= 40:
        return "categorical"
    return "text"


def _numeric_stats(values: pd.Series) -> NumericStats:
    v = values.dropna().astype(float)
    v = v[np.isfinite(v)]
    if v.empty:
        return NumericStats()
    q = v.quantile([0.25, 0.5, 0.75])
    skew = float(v.skew()) if len(v) > 2 else None
    return NumericStats(
        mean=float(v.mean()),
        std=float(v.std()) if len(v) > 1 else 0.0,
        min=float(v.min()),
        p25=float(q.loc[0.25]),
        median=float(q.loc[0.5]),
        p75=float(q.loc[0.75]),
        max=float(v.max()),
        skew=skew if skew is None or np.isfinite(skew) else None,
        zeros=int((v == 0).sum()),
        negatives=int((v < 0).sum()),
    )


def numeric_histogram(values: pd.Series, bins: int = 30) -> dict | None:
    v = values.dropna().astype(float)
    v = v[np.isfinite(v)]
    if v.empty:
        return None
    nunique = v.nunique()
    if nunique <= 15:
        counts = v.value_counts().sort_index()
        return {"type": "bar", "labels": [short_repr(x, 24) for x in counts.index], "counts": counts.tolist()}
    counts, edges = np.histogram(v, bins=min(bins, max(5, int(np.sqrt(len(v))))))
    return {"type": "hist", "edges": edges.tolist(), "counts": counts.tolist()}


def _label(value: object, limit: int = 30) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def categorical_histogram(values: pd.Series) -> dict | None:
    counts = values.dropna().astype(str).value_counts()
    if counts.empty:
        return None
    top = counts.head(MAX_HIST_CATEGORIES)
    labels = [_label(x) for x in top.index]
    data = top.tolist()
    rest = int(counts.iloc[MAX_HIST_CATEGORIES:].sum())
    if rest:
        labels.append(f"Other ({len(counts) - MAX_HIST_CATEGORIES})")
        data.append(rest)
    return {"type": "bar", "labels": labels, "counts": data}


def profile_column(series: pd.Series, name: str | None = None) -> ColumnProfile:
    name = str(name if name is not None else series.name)
    n = len(series)
    missing = int(series.isna().sum())
    kind = infer_kind(series, name)
    non_null = series.dropna()
    try:
        unique = int(non_null.nunique())
    except TypeError:  # unhashable cells, e.g. lists from JSON
        non_null = non_null.astype(str)
        unique = int(non_null.nunique())
    top = []
    if len(non_null):
        try:
            vc = non_null.value_counts().head(MAX_TOP_VALUES)
        except TypeError:
            vc = non_null.astype(str).value_counts().head(MAX_TOP_VALUES)
        top = [{"value": _label(k, 50), "count": int(c)} for k, c in vc.items()]

    numeric = text = hist = None
    if kind in ("numeric", "id") and pd.api.types.is_numeric_dtype(series):
        numeric = _numeric_stats(series)
        hist = numeric_histogram(series) if kind == "numeric" else None
    elif kind == "boolean":
        hist = categorical_histogram(series.astype("object"))
    elif kind == "datetime":
        parsed = series if pd.api.types.is_datetime64_any_dtype(series) else _parse_dates(series)
        parsed = parsed.dropna()
        if len(parsed):
            if getattr(parsed.dt, "tz", None) is not None:
                parsed = parsed.dt.tz_localize(None)
            counts, edges = np.histogram(parsed.astype("int64") // 10**9, bins=30)
            hist = {
                "type": "time",
                "edges": [pd.Timestamp(int(e), unit="s").isoformat() for e in edges],
                "counts": counts.tolist(),
            }
    elif kind in ("categorical",):
        hist = categorical_histogram(non_null)
    if kind in ("text", "categorical", "id") and not pd.api.types.is_numeric_dtype(series):
        lengths = non_null.astype(str).str.len()
        if len(lengths):
            text = TextStats(
                min_length=int(lengths.min()),
                mean_length=float(lengths.mean()),
                max_length=int(lengths.max()),
            )
    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        kind=kind,
        count=n,
        missing=missing,
        missing_fraction=missing / n if n else 0.0,
        unique=unique,
        unique_fraction=unique / (n - missing) if n - missing else 0.0,
        top_values=top,
        numeric=numeric,
        text=text,
        histogram=hist,
    )


def safe_duplicated(df: pd.DataFrame, subset: list[str] | None = None, keep: str | bool = "first") -> pd.Series:
    """``DataFrame.duplicated`` that tolerates unhashable cells."""
    try:
        return df.duplicated(subset=subset, keep=keep)  # type: ignore[arg-type]
    except TypeError:
        frame = df if subset is None else df[subset]
        return frame.astype(str).duplicated(keep=keep)  # type: ignore[arg-type]


def correlation_matrix(df: pd.DataFrame, kinds: dict[str, str], max_columns: int = 40) -> dict | None:
    numeric_cols = [c for c in df.columns if kinds.get(c) in ("numeric", "boolean")
                    and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]
    if len(numeric_cols) < 2:
        return None
    if len(numeric_cols) > max_columns:
        variances = df[numeric_cols].var(numeric_only=True).sort_values(ascending=False)
        numeric_cols = list(variances.index[:max_columns])
    frame = df[numeric_cols]
    if len(frame) > 100_000:
        frame = frame.sample(100_000, random_state=0)
    with np.errstate(all="ignore"):
        corr = frame.astype(float).corr(method="spearman")
    return {
        "method": "spearman",
        "columns": numeric_cols,
        "matrix": [[None if pd.isna(x) else round(float(x), 4) for x in row] for row in corr.to_numpy()],
    }


def profile_split(df: pd.DataFrame, name: str = "data") -> SplitProfile:
    columns = [profile_column(df[c], c) for c in df.columns]
    kinds = {c.name: c.kind for c in columns}
    missing_cells = int(df.isna().sum().sum())
    total = df.shape[0] * df.shape[1]
    return SplitProfile(
        name=name,
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        missing_cells=missing_cells,
        missing_fraction=missing_cells / total if total else 0.0,
        duplicate_rows=int(safe_duplicated(df).sum()) if len(df) else 0,
        column_profiles=columns,
        correlations=correlation_matrix(df, kinds),
    )


def profile(df: pd.DataFrame, name: str = "data") -> SplitProfile:
    """Public alias for :func:`profile_split`."""
    return profile_split(df, name)
