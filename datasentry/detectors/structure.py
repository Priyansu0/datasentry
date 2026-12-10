"""Dataset structure: empty or tiny tables, exported index columns, awkward column names, redundant features."""

from __future__ import annotations

import re

import numpy as np

from .._utils import col_list, plural, py_list
from ..models import Category, Issue, Severity
from .base import Detector, SplitContext, register


@register
class StructureDetector(Detector):
    name = "structure"
    description = "Empty or very small datasets, exported index columns and problematic column names."

    def run(self, ctx: SplitContext) -> list[Issue]:
        df, n = ctx.df, ctx.n
        issues: list[Issue] = []
        if n == 0:
            return [self.issue(
                "structure.empty", "The dataset has no rows",
                severity=Severity.CRITICAL, category=Category.COMPLETENESS,
                description="The file was read successfully but contains only a header.",
                why="There is nothing to train or evaluate on.",
                suggestion="Check the export or the path.",
            )]
        n_features = len(ctx.feature_columns())
        if n < 100:
            issues.append(self.issue(
                "structure.small", f"Only {plural(n, 'row')}",
                severity=Severity.INFO, category=Category.COMPLETENESS,
                description=f"This dataset has {n:,} rows; statistical checks are less reliable at this size.",
                why="Small datasets give noisy evaluation scores and models that overfit easily.",
                suggestion="Use cross-validation instead of a single split, and prefer simple models.",
            ))
        elif n_features and n < 5 * n_features:
            issues.append(self.issue(
                "structure.wide", f"More features than the data can support ({n_features} features, {n:,} rows)",
                severity=Severity.INFO, category=Category.COMPLETENESS,
                description=f"There are fewer than 5 rows per feature ({n / n_features:.1f}).",
                why="With few rows per feature, models fit noise and feature importances are unreliable.",
                suggestion="Reduce the number of features (selection or regularisation) or collect more rows.",
            ))

        unnamed = [c for c in df.columns if str(c).lower().startswith("unnamed:")]
        if unnamed:
            issues.append(self.issue(
                "structure.index_column", f"Saved index column{'s' if len(unnamed) > 1 else ''} {col_list(unnamed)}",
                severity=Severity.WARNING, category=Category.VALIDITY,
                description=f"{col_list(unnamed)} look like a pandas index written to the file "
                "with df.to_csv() without index=False.",
                why="The row index becomes a feature. It carries no information about the examples, "
                "but it does encode row order, which can leak how the data was sorted.",
                suggestion="Drop the column, and save future files with index=False.",
                fix_code=f"df = df.drop(columns={py_list(unnamed)})\ndf.to_csv(path, index=False)",
                columns=unnamed,
            ))

        awkward = [c for c in df.columns if str(c) != str(c).strip() or re.search(r"[\n\t\r]", str(c))]
        if awkward:
            issues.append(self.issue(
                "structure.column_names", "Column names with leading/trailing spaces or line breaks",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"{col_list([repr(c) for c in awkward])} contain stray whitespace.",
                why="df['price'] will not find a column named ' price', which causes confusing KeyErrors.",
                suggestion="Strip whitespace from column names.",
                fix_code="df.columns = df.columns.str.strip()",
                columns=[str(c) for c in awkward],
            ))
        return issues


@register
class CorrelationDetector(Detector):
    name = "correlation"
    description = "Pairs of numeric features that are nearly perfectly correlated (redundant)."

    def run(self, ctx: SplitContext) -> list[Issue]:
        corr = ctx.profile.correlations
        if not corr:
            return []
        cols = corr["columns"]
        matrix = np.array([[np.nan if v is None else v for v in row] for row in corr["matrix"]], dtype=float)
        threshold = ctx.config.thresholds.correlation
        issues = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = matrix[i, j]
                a, b = cols[i], cols[j]
                if np.isnan(r) or abs(r) < threshold or ctx.target in (a, b):
                    continue
                issues.append(self.issue(
                    "correlation.redundant", f"'{a}' and '{b}' are almost perfectly correlated",
                    severity=Severity.INFO, category=Category.CONSISTENCY,
                    description=f"Spearman (rank) correlation between '{a}' and '{b}' is {r:+.3f}.",
                    why="Redundant features add no information, make linear-model coefficients "
                    "unstable, and split feature importance between the pair.",
                    suggestion="Keep one of the two (or combine them).",
                    fix_code=f"df = df.drop(columns=[{b!r}])",
                    columns=[a, b], details={"spearman": r},
                ))
                if len(issues) >= 25:
                    return issues
        return issues
