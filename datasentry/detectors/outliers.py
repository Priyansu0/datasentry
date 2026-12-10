"""Outliers: extreme values (IQR fences) and infinite values in numeric columns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._utils import num, pct, plural
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register
from .missing_values import NUMERIC_SENTINELS


@register
class OutliersDetector(Detector):
    name = "outliers"
    description = "Extreme values outside k×IQR fences, heavy tails, and infinite values."

    def run(self, ctx: SplitContext) -> list[Issue]:
        issues: list[Issue] = []
        k = ctx.config.thresholds.outlier_iqr_k
        warn = ctx.config.thresholds.outlier_warning
        for col in ctx.df.columns:
            col = str(col)
            prof = ctx.col(col)
            s = ctx.df[col]
            if prof is None or prof.kind != "numeric" or not pd.api.types.is_numeric_dtype(s):
                continue
            values = s.dropna().astype(float)
            inf = int(np.isinf(values).sum())
            if inf:
                issues.append(self.issue(
                    "outliers.infinite", f"Column '{col}' contains infinite values",
                    severity=Severity.CRITICAL, category=Category.VALIDITY,
                    description=f"{inf:,} values in '{col}' are ±infinity.",
                    why="Infinite values crash most training libraries or silently turn losses into NaN.",
                    suggestion="Find where they come from (often division by zero) and replace them.",
                    fix_code=f"df[{col!r}] = df[{col!r}].replace([np.inf, -np.inf], np.nan)",
                    columns=[col], affected_rows=inf, affected_fraction=inf / ctx.n,
                ))
            values = values[np.isfinite(values)]
            # Placeholder codes such as -999 are reported by the missing-values check.
            for sentinel in NUMERIC_SENTINELS:
                if (values == sentinel).sum() >= 3:
                    values = values[values != sentinel]
            if len(values) < 20 or values.nunique() <= 10:
                continue
            # Skewed, strictly positive data (prices, counts, durations) is judged on a log scale,
            # otherwise the natural long tail of a log-normal distribution looks like outliers.
            log_scale = bool(values.min() >= 0 and values.skew() > 1.5)
            scaled = np.log1p(values) if log_scale else values
            q1, q3 = scaled.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr <= 0:
                continue
            low, high = q1 - k * iqr, q3 + k * iqr
            mask = (scaled < low) | (scaled > high)
            if log_scale:
                low, high = float(np.expm1(low)), float(np.expm1(high))
            count = int(mask.sum())
            if count == 0:
                continue
            frac = count / len(values)
            extreme = values[mask]
            # Most extreme = furthest outside the fences, measured on the scale used for the test.
            s_ext = scaled[mask].to_numpy()
            q_low, q_high = q1 - k * iqr, q3 + k * iqr
            distance = np.maximum(q_low - s_ext, s_ext - q_high)
            ordered = extreme.iloc[np.argsort(-distance, kind="stable")]
            heavy_tail = frac > 0.05
            if heavy_tail:
                title = f"Column '{col}' has a heavy-tailed distribution"
                description = (
                    f"{pct(frac)} of values in '{col}' fall outside {k:g}×IQR of the middle 50%{' (log scale)' if log_scale else ''} "
                    f"({num(low)} to {num(high)}). That many extremes usually means a skewed distribution, "
                    "not bad data."
                )
                suggestion = "Consider a log or rank transform, or a model that is robust to scale."
                fix_code = f"df[{col!r}] = np.log1p(df[{col!r}].clip(lower=0))"
            else:
                title = f"{plural(count, 'extreme value')} in '{col}'"
                description = (
                    f"{count:,} values in '{col}' lie outside {k:g}×IQR of the middle 50%{' (log scale)' if log_scale else ''} "
                    f"(expected range {num(low)} to {num(high)}); the most extreme is {num(ordered.iloc[0])}."
                )
                suggestion = (
                    "Check whether these are data-entry or unit errors. If they are real, "
                    "keep them; otherwise clip or remove them."
                )
                fix_code = f"df[{col!r}] = df[{col!r}].clip({low:.6g}, {high:.6g})"
            issues.append(self.issue(
                "outliers.heavy_tail" if heavy_tail else "outliers.extreme",
                title,
                severity=Severity.WARNING if (frac >= warn and not heavy_tail) else Severity.INFO,
                category=Category.VALIDITY,
                confidence=Confidence.SUSPECTED,
                description=description,
                why="Extreme values can dominate squared-error losses, distort feature scaling, "
                "and are often typos or unit mix-ups (grams vs kilograms, cents vs dollars).",
                suggestion=suggestion,
                fix_code=fix_code,
                columns=[col], affected_rows=count, affected_fraction=count / ctx.n,
                examples=[float(x) for x in ordered.head(5)],
                details={"lower_fence": low, "upper_fence": high, "log_scale": log_scale},
            ))
        return issues
