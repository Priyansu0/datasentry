"""Distribution-shift statistics implemented with NumPy only (no SciPy dependency)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

EPS = 1e-4


def psi_from_counts(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two count vectors over the same bins."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.sum() == 0 or a.sum() == 0:
        return 0.0
    e = np.clip(e / e.sum(), EPS, None)
    a = np.clip(a / a.sum(), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(old: pd.Series, new: pd.Series, bins: int = 10) -> float:
    o = old.dropna().astype(float)
    n = new.dropna().astype(float)
    o, n = o[np.isfinite(o)], n[np.isfinite(n)]
    if o.empty or n.empty:
        return 0.0
    edges = np.unique(np.quantile(o, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([o.min() - 0.5, o.min() + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    return psi_from_counts(np.histogram(o, edges)[0], np.histogram(n, edges)[0])


def categorical_psi(old: pd.Series, new: pd.Series, top: int = 50) -> float:
    oc = old.dropna().astype(str).value_counts()
    nc = new.dropna().astype(str).value_counts()
    cats = list(oc.index[:top]) + [c for c in nc.index[:top] if c not in oc.index[:top]]
    e = np.array([oc.get(c, 0) for c in cats] + [oc[~oc.index.isin(cats)].sum()])
    a = np.array([nc.get(c, 0) for c in cats] + [nc[~nc.index.isin(cats)].sum()])
    return psi_from_counts(e, a)


def ks_2samp(old: pd.Series, new: pd.Series) -> tuple[float, float]:
    """Two-sample Kolmogorov–Smirnov statistic and asymptotic p-value."""
    a = np.sort(old.dropna().astype(float).to_numpy())
    b = np.sort(new.dropna().astype(float).to_numpy())
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return 0.0, 1.0
    data = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, data, side="right") / len(a)
    cdf_b = np.searchsorted(b, data, side="right") / len(b)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    ne = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    if lam < 1e-3:
        return d, 1.0
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def drift_level(psi: float, moderate: float = 0.10, significant: float = 0.25) -> str:
    if psi >= significant:
        return "significant"
    if psi >= moderate:
        return "moderate"
    return "none"


def row_hashes(df: pd.DataFrame, columns: list[str] | None = None) -> pd.Series:
    """Stable per-row hash, tolerant of unhashable and mixed-type cells."""
    frame = df if columns is None else df[columns]
    try:
        return pd.util.hash_pandas_object(frame, index=False)
    except TypeError:
        return pd.util.hash_pandas_object(frame.astype(str), index=False)


def purity(feature: pd.Series, target: pd.Series, bins: int = 20) -> tuple[float, int] | None:
    """Balanced accuracy of predicting ``target`` from ``feature`` alone with a lookup table.

    Each group (category, or quantile bin for numeric features) predicts its
    majority class. Balanced accuracy (mean per-class recall) is used so that a
    feature cannot look predictive just by echoing the majority class of an
    imbalanced target. Returns (score, groups), or None when the feature is unusable.
    """
    mask = feature.notna() & target.notna()
    f, t = feature[mask], target[mask].astype(str)
    if len(f) < 20:
        return None
    if pd.api.types.is_numeric_dtype(f) and f.nunique() > bins:
        try:
            f = pd.qcut(f.rank(method="first"), q=bins, labels=False, duplicates="drop")
        except ValueError:
            return None
    else:
        f = f.astype(str)
    groups = f.nunique()
    if groups < 2 or groups > len(f) / 10:  # need ~10+ rows per group to mean anything
        return None
    table = pd.crosstab(f, t)
    predicted = table.idxmax(axis=1)
    recalls = [
        table.loc[predicted[predicted == cls].index, cls].sum() / table[cls].sum()
        for cls in table.columns
    ]
    return float(np.mean(recalls)), int(groups)
