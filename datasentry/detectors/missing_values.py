"""Missing values: empty cells, empty columns, unlabeled rows and disguised nulls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._utils import col_list, num, pct, plural, py_list
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register

DISGUISED_TOKENS = {
    "", "na", "n/a", "n.a.", "nan", "null", "nil", "?", "-", "--", "---",
    "missing", "undefined", "#n/a", "not available", "blank", "empty",
}
# Words that are placeholders when rare but can be real categories when common.
WEAK_TOKENS = {"none", "unknown"}
WEAK_MAX_SHARE = 0.25
NUMERIC_SENTINELS = (-999, -9999, -99999, -999999, 999, 9999, 99999, 999999)

WHY_MISSING = (
    "Most models cannot train on missing values, and silently dropping or "
    "filling them changes the data the model learns from. If values are missing "
    "for a reason (for example, a sensor was off), that pattern is itself information."
)


@register
class MissingValuesDetector(Detector):
    name = "missing_values"
    description = "Empty cells, empty columns, unlabeled rows and disguised missing values."

    def run(self, ctx: SplitContext) -> list[Issue]:
        df, n, t = ctx.df, ctx.n, ctx.config.thresholds
        if n == 0:
            return []
        issues: list[Issue] = []
        counts = df.isna().sum()
        small: list[str] = []
        for col, missing in counts.items():
            col = str(col)
            if missing == 0 or col == ctx.target:
                continue
            frac = missing / n
            if missing == n:
                issues.append(self.issue(
                    "missing.empty_column", f"Column '{col}' is completely empty",
                    severity=Severity.WARNING, category=Category.COMPLETENESS,
                    description=f"All {n:,} values in '{col}' are missing.",
                    why="An empty column carries no information and only adds noise and memory use.",
                    suggestion="Drop the column, or check whether the export lost its values.",
                    fix_code=f"df = df.drop(columns=[{col!r}])",
                    columns=[col], affected_rows=n, affected_fraction=1.0,
                ))
            elif frac >= t.missing_critical:
                issues.append(self._column_issue(col, int(missing), n, Severity.CRITICAL))
            elif frac >= t.missing_warning:
                issues.append(self._column_issue(col, int(missing), n, Severity.WARNING))
            else:
                small.append(col)

        if small:
            total = int(counts[small].sum())
            issues.append(self.issue(
                "missing.low", f"{plural(len(small), 'column')} with a few missing values",
                severity=Severity.INFO, category=Category.COMPLETENESS,
                description=(
                    f"{col_list(small)} each have less than {pct(t.missing_warning, 0)} missing values "
                    f"({total:,} cells in total)."
                ),
                why=WHY_MISSING,
                suggestion="Impute these values (median for numbers, most frequent value for categories) "
                "or drop the affected rows if they are few.",
                fix_code=f"df[{py_list(small)}] = df[{py_list(small)}].fillna(df[{py_list(small)}].median(numeric_only=True))",
                columns=small, affected_rows=total,
                details={c: int(counts[c]) for c in small},
            ))

        if ctx.target and ctx.target in df.columns:
            missing_t = int(counts[ctx.target])
            if missing_t:
                frac = missing_t / n
                issues.append(self.issue(
                    "missing.target", f"{plural(missing_t, 'row')} without a label",
                    severity=Severity.CRITICAL if frac >= t.missing_warning else Severity.WARNING,
                    category=Category.COMPLETENESS,
                    description=f"The target column '{ctx.target}' is empty in {missing_t:,} rows ({pct(frac)}).",
                    why="Rows without a label cannot be used for supervised training or evaluation; "
                    "if the label is missing for a reason, dropping them can bias the model.",
                    suggestion="Drop unlabeled rows before training, or label them.",
                    fix_code=f"df = df.dropna(subset=[{ctx.target!r}])",
                    columns=[ctx.target], affected_rows=missing_t, affected_fraction=frac,
                ))

        issues.extend(self._disguised(ctx))
        issues.extend(self._sparse_rows(ctx))
        return issues

    def _column_issue(self, col: str, missing: int, n: int, severity: Severity) -> Issue:
        frac = missing / n
        drop_hint = "Consider dropping the column" if severity == Severity.CRITICAL else "Impute the values"
        return self.issue(
            "missing.high", f"Column '{col}' is {pct(frac, 0)} missing",
            severity=severity, category=Category.COMPLETENESS,
            description=f"{missing:,} of {n:,} values in '{col}' are missing ({pct(frac)}).",
            why=WHY_MISSING,
            suggestion=f"{drop_hint}, or add a '{col}_missing' indicator column so the model can "
            "use the fact that the value was absent.",
            fix_code=(
                f"df[{col + '_missing'!r}] = df[{col!r}].isna()\n"
                f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].median())  # or .mode()[0] for categories"
            ),
            columns=[col], affected_rows=missing, affected_fraction=frac,
        )

    def _disguised(self, ctx: SplitContext) -> list[Issue]:
        issues = []
        df, n = ctx.df, ctx.n
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                values = s.dropna()
                if values.empty:
                    continue
                normalized = values.astype(str).str.strip().str.lower()
                mask = normalized.isin(DISGUISED_TOKENS)
                for token in WEAK_TOKENS:
                    weak = normalized == token
                    if 0 < weak.mean() <= WEAK_MAX_SHARE:
                        mask |= weak
                hits = int(mask.sum())
                if hits and hits < len(values):
                    tokens = values[mask].astype(str).value_counts().head(5)
                    issues.append(self.issue(
                        "missing.disguised", f"Column '{col}' hides missing values as text",
                        severity=Severity.WARNING, category=Category.COMPLETENESS,
                        description=(
                            f"{hits:,} values in '{col}' are placeholders such as "
                            + ", ".join(repr(k) for k in tokens.index)
                            + " rather than real missing values."
                        ),
                        why="Placeholders are counted as a real category, so the model treats "
                        "'unknown' as a meaningful value and missing-value checks miss them.",
                        suggestion="Convert the placeholders to proper missing values when loading.",
                        fix_code=f"df[{col!r}] = df[{col!r}].replace({list(tokens.index)!r}, pd.NA)",
                        columns=[col], affected_rows=hits, affected_fraction=hits / n,
                        details={str(k): int(v) for k, v in tokens.items()},
                    ))
            elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                values = s.dropna()
                if len(values) < 20:
                    continue
                for sentinel in NUMERIC_SENTINELS:
                    hits = int((values == sentinel).sum())
                    if hits / len(values) < 0.005 or hits < 3:
                        continue
                    rest = values[values != sentinel]
                    if rest.empty:
                        continue
                    q1, q3 = rest.quantile([0.25, 0.75])
                    iqr = max(q3 - q1, 1e-9)
                    if sentinel < q1 - 3 * iqr or sentinel > q3 + 3 * iqr:
                        issues.append(self.issue(
                            "missing.sentinel", f"Column '{col}' may use {sentinel} as a missing-value code",
                            severity=Severity.WARNING, category=Category.COMPLETENESS,
                            confidence=Confidence.SUSPECTED,
                            description=(
                                f"The value {sentinel} appears {hits:,} times in '{col}' and lies far "
                                f"outside the range of the other values ({num(rest.min())} to {num(rest.max())})."
                            ),
                            why="Numeric placeholders like -999 distort means, scaling and model "
                            "weights because they are treated as real measurements.",
                            suggestion=f"If {sentinel} means 'unknown', replace it with a missing value.",
                            fix_code=f"df[{col!r}] = df[{col!r}].replace({sentinel}, np.nan)",
                            columns=[col], affected_rows=hits, affected_fraction=hits / n,
                            details={"value": sentinel},
                        ))
                        break
        return issues

    def _sparse_rows(self, ctx: SplitContext) -> list[Issue]:
        df, n = ctx.df, ctx.n
        if df.shape[1] < 4:
            return []
        row_missing = df.isna().mean(axis=1)
        sparse = int((row_missing > 0.5).sum())
        if sparse == 0 or sparse / n < 0.01:
            return []
        return [self.issue(
            "missing.sparse_rows", f"{plural(sparse, 'row')} {'is' if sparse == 1 else 'are'} mostly empty",
            severity=Severity.WARNING, category=Category.COMPLETENESS,
            description=f"{sparse:,} rows ({pct(sparse / n)}) have more than half of their fields missing.",
            why="Mostly-empty rows are often broken records, partial exports or placeholders, "
            "and imputing most of a row invents data.",
            suggestion="Inspect these rows; drop them if they are broken records.",
            fix_code="df = df[df.isna().mean(axis=1) <= 0.5]",
            affected_rows=sparse, affected_fraction=sparse / n,
            example_rows=[int(i) if isinstance(i, (int, np.integer)) else str(i)
                          for i in row_missing[row_missing > 0.5].index[:5]],
        )]
