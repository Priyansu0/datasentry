"""Small helpers shared across modules."""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any

import numpy as np
import pandas as pd


def to_builtin(value: Any) -> Any:
    """Convert numpy / pandas values into JSON-serialisable Python builtins."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_builtin(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None if math.isnan(f) else ("inf" if f > 0 else "-inf")
        return f
    if isinstance(value, (pd.Timestamp, _dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return str(value)
    if value is pd.NaT:
        return None
    if isinstance(value, (str, int)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def short_repr(value: Any, limit: int = 60) -> str:
    """Readable, length-limited representation of a cell value."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        text = str(int(value)) if not math.isnan(value) else "NaN"
    elif isinstance(value, float):
        text = f"{value:.6g}"
    else:
        text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def pct(fraction: float | None, digits: int = 1) -> str:
    """Format a fraction as a percentage string."""
    if fraction is None:
        return "n/a"
    value = fraction * 100
    if 0 < value < 10 ** (-digits):
        return f"<{10 ** (-digits):g}%"
    return f"{value:.{digits}f}%"


def plural(n: int, word: str, suffix: str = "s") -> str:
    return f"{n:,} {word}{'' if n == 1 else suffix}"


def agree(n: int, one: str, many: str) -> str:
    """Pick the verb form that agrees with ``n``: agree(1, "is", "are") -> "is"."""
    return one if n == 1 else many


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"  # pragma: no cover


def col_list(columns: list[str], limit: int = 5) -> str:
    """'a', 'b' and 3 more."""
    quoted = [f"'{c}'" for c in columns[:limit]]
    extra = len(columns) - limit
    if extra > 0:
        return ", ".join(quoted) + f" and {extra} more"
    if len(quoted) <= 1:
        return "".join(quoted)
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


def py_list(columns: list[str]) -> str:
    return "[" + ", ".join(repr(c) for c in columns) + "]"


def compact(value: float) -> str:
    """Short axis-style number: 5.6k, 1.2M, 0.25."""
    v = float(value)
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= div:
            return f"{v / div:.3g}{suffix}"
    return f"{v:.3g}"


def num(value: float | None) -> str:
    """Human-friendly number: 43,890 · 0.0123 · 1.5e-07."""
    if value is None:
        return "n/a"
    v = float(value)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "∞" if v > 0 else "-∞"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if v == 0 or abs(v) >= 0.001:
        return f"{v:.4g}"
    return f"{v:.2e}"
