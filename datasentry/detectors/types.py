"""Validity: mixed types, numbers stored as text, constant columns, inconsistent categories."""

from __future__ import annotations

import pandas as pd

from .._utils import pct, short_repr
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register


def _cats(n: int) -> str:
    return f"{n} category" if n == 1 else f"{n} categories"


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


@register
class DataTypesDetector(Detector):
    name = "data_types"
    description = "Mixed types, numbers or dates stored as text, constant columns, inconsistent category spelling, ID-like columns."

    def run(self, ctx: SplitContext) -> list[Issue]:
        if ctx.n == 0:
            return []
        issues: list[Issue] = []
        for col in ctx.df.columns:
            col = str(col)
            s = ctx.df[col]
            prof = ctx.col(col)
            if prof is None or prof.kind == "empty":
                continue
            issues.extend(self._constant(ctx, col, s))
            if _is_text(s):
                issues.extend(self._mixed_types(ctx, col, s))
                issues.extend(self._numeric_text(ctx, col, s))
                if prof.kind == "categorical":
                    issues.extend(self._inconsistent_categories(ctx, col, s))
                if prof.kind == "datetime":
                    issues.append(self.issue(
                        "types.dates_as_text", f"Column '{col}' stores dates as text",
                        severity=Severity.INFO, category=Category.VALIDITY,
                        description=f"Values in '{col}' look like dates but are stored as strings.",
                        why="Dates stored as text sort alphabetically, cannot be compared, and "
                        "models cannot extract useful features (weekday, month, time since) from them.",
                        suggestion="Parse the column as a datetime.",
                        fix_code=f"df[{col!r}] = pd.to_datetime(df[{col!r}], errors='coerce')",
                        columns=[col],
                    ))
            if prof.kind == "id" and col != ctx.target and not col.lower().startswith("unnamed:"):
                issues.append(self.issue(
                    "types.identifier", f"Column '{col}' looks like an identifier",
                    severity=Severity.INFO, category=Category.VALIDITY,
                    description=f"Every value in '{col}' is unique, so it identifies rows rather than describing them.",
                    why="Identifier columns let a model memorise individual rows instead of learning "
                    "patterns, and they rarely generalise to new data.",
                    suggestion="Exclude it from the model's features; keep it for joining and for "
                    "grouped train/test splits.",
                    fix_code=f"X = df.drop(columns=[{col!r}])",
                    columns=[col],
                ))
            elif (
                prof.kind == "categorical" and prof.unique > 50 and prof.unique_fraction > 0.5
                and col != ctx.target
            ):
                issues.append(self.issue(
                    "types.high_cardinality", f"Column '{col}' has {prof.unique:,} distinct categories",
                    severity=Severity.INFO, category=Category.VALIDITY,
                    description=f"'{col}' has {prof.unique:,} distinct values ({pct(prof.unique_fraction)} of rows).",
                    why="One-hot encoding this column creates thousands of sparse features, and most "
                    "categories appear too rarely to learn from.",
                    suggestion="Group rare categories into 'other', or use target/frequency encoding.",
                    columns=[col],
                ))
        return issues

    def _constant(self, ctx: SplitContext, col: str, s: pd.Series) -> list[Issue]:
        try:
            counts = s.value_counts(dropna=False)
        except TypeError:
            counts = s.astype(str).value_counts(dropna=False)
        if counts.empty:
            return []
        if len(counts) == 1:
            return [self.issue(
                "types.constant", f"Column '{col}' has a single value",
                severity=Severity.WARNING, category=Category.VALIDITY,
                description=f"Every row of '{col}' is {short_repr(counts.index[0])}.",
                why="A constant column cannot help a model distinguish between examples.",
                suggestion="Drop the column.",
                fix_code=f"df = df.drop(columns=[{col!r}])",
                columns=[col],
            )]
        top_frac = counts.iloc[0] / len(s)
        if len(s) >= 100 and top_frac >= ctx.config.thresholds.near_constant and col != ctx.target:
            return [self.issue(
                "types.near_constant", f"Column '{col}' is almost constant",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"{pct(top_frac)} of rows in '{col}' have the value {short_repr(counts.index[0])}.",
                why="Near-constant features carry very little signal and can cause unstable models "
                "when the rare values fall entirely into one split.",
                suggestion="Check whether the rare values are meaningful; otherwise drop the column.",
                columns=[col],
            )]
        return []

    @staticmethod
    def _distinct(s: pd.Series) -> pd.Series:
        """Distinct non-null values with their counts (checks run once per distinct value)."""
        try:
            return s.dropna().value_counts()
        except TypeError:
            return s.dropna().astype(str).value_counts()

    def _mixed_types(self, ctx: SplitContext, col: str, s: pd.Series) -> list[Issue]:
        counts = self._distinct(s)
        if counts.empty:
            return []
        names = pd.Series([type(v).__name__ for v in counts.index], index=range(len(counts)))
        types = pd.Series(counts.to_numpy()).groupby(names.to_numpy()).sum().sort_values(ascending=False)
        if len(types) <= 1:
            return []
        first = {}
        for v in counts.index:
            first.setdefault(type(v).__name__, v)
        examples = [f"{short_repr(first[t])} ({t})" for t in types.index[:4]]
        return [self.issue(
            "types.mixed", f"Column '{col}' mixes {', '.join(types.index[:3])} values",
            severity=Severity.WARNING, category=Category.VALIDITY,
            description=f"'{col}' contains values of {len(types)} Python types: "
            + ", ".join(f"{t} ({c:,})" for t, c in types.items()) + ".",
            why="Mixed types usually mean the column was assembled from several sources. "
            "Encoders will treat 1 and '1' as different categories, and arithmetic on the column fails.",
            suggestion="Convert the column to a single type.",
            fix_code=f"df[{col!r}] = df[{col!r}].astype(str)  # or pd.to_numeric(..., errors='coerce')",
            columns=[col], examples=examples, details={str(k): int(v) for k, v in types.items()},
        )]

    def _numeric_text(self, ctx: SplitContext, col: str, s: pd.Series) -> list[Issue]:
        counts = self._distinct(s)
        total = int(counts.sum())
        if total < 5:
            return []
        as_str = pd.Series(counts.index.astype(str)).str.strip().str.replace(",", "", regex=False)
        as_str = as_str.str.replace(r"^[$€£]", "", regex=True).str.replace(r"%$", "", regex=True)
        parsed_ok = pd.to_numeric(as_str, errors="coerce").notna().to_numpy()
        weights = counts.to_numpy()
        ok = float(weights[parsed_ok].sum() / total)
        if ok == 1.0:
            return [self.issue(
                "types.numeric_as_text", f"Column '{col}' stores numbers as text",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"Every value in '{col}' is a number, but the column is stored as text.",
                why="Text columns are treated as categories, so the model loses the ordering and "
                "distances between values.",
                suggestion="Convert the column to a numeric type.",
                fix_code=f"df[{col!r}] = pd.to_numeric(df[{col!r}].astype(str).str.replace(',', ''), errors='coerce')",
                columns=[col],
            )]
        if ok >= 0.9:
            bad_values = [str(v) for v in counts.index[~parsed_ok]]
            n_bad = int(weights[~parsed_ok].sum())
            return [self.issue(
                "types.invalid_numbers", f"Column '{col}' is numeric but contains {n_bad:,} non-numeric values",
                severity=Severity.WARNING, category=Category.VALIDITY,
                description=(
                    f"{pct(ok)} of values in '{col}' are numbers; {n_bad:,} are not, e.g. "
                    + ", ".join(repr(v) for v in bad_values[:5]) + "."
                ),
                why="A handful of bad values forces the whole column to be stored as text, "
                "so it loses its numeric meaning.",
                suggestion="Fix the bad values at the source, or coerce them to missing values.",
                fix_code=f"df[{col!r}] = pd.to_numeric(df[{col!r}], errors='coerce')",
                columns=[col], affected_rows=n_bad, affected_fraction=n_bad / ctx.n,
                examples=bad_values[:10],
            )]
        return []

    def _inconsistent_categories(self, ctx: SplitContext, col: str, s: pd.Series) -> list[Issue]:
        values = s.dropna().astype(str)
        raw = values.unique()
        normalized = pd.Series(raw).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        groups = pd.Series(raw).groupby(normalized.values).agg(list)
        variants = groups[groups.map(len) > 1]
        if variants.empty:
            return []
        affected = int(values.isin([v for group in variants for v in group]).sum())
        examples = [" / ".join(repr(v) for v in group[:4]) for group in variants.head(5)]
        counts = values.value_counts()
        mapping: dict[str, str] = {}
        for group in variants:
            # The most frequent spelling wins; ties go to the tidiest (stripped) form.
            best = max(group, key=lambda v: (counts.get(v, 0), v == v.strip(), -len(v)))
            canonical = " ".join(best.split())
            mapping.update({v: canonical for v in group if v != canonical})
        return [self.issue(
            "types.inconsistent_categories",
            f"Column '{col}' spells the same category in different ways",
            severity=Severity.WARNING, category=Category.CONSISTENCY,
            confidence=Confidence.CONFIRMED,
            description=(
                f"{_cats(len(variants))} in '{col}' "
                f"appear{'s' if len(variants) == 1 else ''} with different capitalisation or "
                f"spacing, for example {examples[0]}."
            ),
            why="The model sees 'Male', 'male' and 'male ' as three unrelated categories, "
            "which splits their statistics and adds noise.",
            suggestion="Map every variant to one spelling.",
            fix_code=f"df[{col!r}] = df[{col!r}].replace({mapping!r})",
            columns=[col], affected_rows=affected, affected_fraction=affected / ctx.n,
            examples=examples, details={"mapping": mapping},
        )]
