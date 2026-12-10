"""Leakage inside one table: features that give away the target, and sorted data.

Leakage findings are almost always *suspected*: DataSentry can show that a
feature predicts the target suspiciously well, but only someone who knows how
the data was collected can confirm the feature would not exist at prediction time.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .._utils import pct
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register

WHY_LEAK = (
    "If a feature encodes the answer (for example it was computed from the label, or is only "
    "known after the outcome happens), the model looks excellent in evaluation and fails in production."
)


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


@register
class LeakageDetector(Detector):
    name = "leakage"
    description = "Features that predict the target almost perfectly, target-like column names, and data sorted by target."

    def skip_reason(self, ctx: SplitContext) -> str | None:
        if not ctx.target or ctx.target not in ctx.df.columns:
            return "no target column"
        return None

    def run(self, ctx: SplitContext) -> list[Issue]:
        assert ctx.target
        df = ctx.sample()
        target = df[ctx.target]
        t_prof = ctx.col(ctx.target)
        regression = bool(
            t_prof and t_prof.kind in ("numeric", "id") and t_prof.unique > 20
            and pd.api.types.is_numeric_dtype(target)
        )
        issues: list[Issue] = []
        threshold = ctx.config.thresholds.leakage_purity

        labeled = target.dropna()
        n_classes = labeled.astype(str).nunique()
        baseline = 1.0 / n_classes if n_classes else 1.0  # balanced accuracy of guessing
        min_class = labeled.astype(str).value_counts().min() if n_classes else 0

        for col in df.columns:
            col = str(col)
            if col == ctx.target or col in ctx.config.ignore_columns:
                continue
            prof = ctx.col(col)
            if prof is None or prof.kind in ("empty", "text") or prof.unique <= 1:
                continue
            feature = df[col]
            if regression:
                if prof.kind not in ("numeric", "boolean", "id") or not pd.api.types.is_numeric_dtype(feature):
                    continue
                pair = pd.concat([feature, target], axis=1).dropna()
                if len(pair) < 20:
                    continue
                with np.errstate(all="ignore"):
                    r = pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank())  # Spearman without SciPy
                if pd.notna(r) and abs(r) >= threshold:
                    issues.append(self._leak_issue(ctx, col, f"rank correlation {r:+.3f}", {"spearman": r}))
                continue
            if n_classes < 2 or n_classes > 50 or min_class < 5:
                continue  # too few examples of some class for the test to mean anything
            result = purity(feature, target)
            if result is None:
                continue
            p, groups = result
            lift = (p - baseline) / (1 - baseline)
            if p >= threshold and lift >= 0.9:
                if prof.kind == "id":
                    issues.append(self.issue(
                        "leakage.id_predicts_target", f"Identifier '{col}' predicts the target",
                        severity=Severity.WARNING, category=Category.LEAKAGE,
                        confidence=Confidence.SUSPECTED,
                        description=(
                            f"Ranges of '{col}' map onto '{ctx.target}' with {pct(p)} accuracy "
                            f"balanced accuracy (chance level {pct(baseline)}). IDs were probably assigned "
                            "in an order that follows the label."
                        ),
                        why="A model can learn the ID ranges instead of real patterns, and a naive "
                        "train/test split by row order gives a misleading evaluation.",
                        suggestion=f"Drop '{col}' from the features and shuffle before splitting.",
                        fix_code=f"X = df.drop(columns=[{col!r}, {ctx.target!r}])",
                        columns=[col, ctx.target], details={"purity": p, "baseline": baseline},
                    ))
                else:
                    issues.append(self._leak_issue(
                        ctx, col, f"{pct(p)} balanced accuracy from this column alone (chance {pct(baseline)}, "
                        f"{groups} groups)", {"purity": p, "baseline": baseline, "groups": groups},
                    ))

        issues.extend(self._name_echo(ctx))
        if not regression:
            issues.extend(self._sorted_by_target(ctx))
        return issues

    def _leak_issue(self, ctx: SplitContext, col: str, evidence: str, details: dict) -> Issue:
        return self.issue(
            "leakage.target_proxy", f"Feature '{col}' almost perfectly predicts '{ctx.target}'",
            severity=Severity.CRITICAL, category=Category.LEAKAGE, confidence=Confidence.SUSPECTED,
            description=f"'{col}' alone predicts the target: {evidence}.",
            why=WHY_LEAK,
            suggestion=f"Confirm that '{col}' is available at prediction time and is not derived "
            "from the label. If in doubt, train without it and compare.",
            fix_code=f"X = df.drop(columns=[{col!r}, {ctx.target!r}])",
            columns=[col, ctx.target], details=details,
        )

    def _name_echo(self, ctx: SplitContext) -> list[Issue]:
        target = str(ctx.target)
        stem = re.sub(r"[^a-z0-9]", "", target.lower())
        if len(stem) < 3:
            return []
        hits = []
        for col in ctx.df.columns:
            col = str(col)
            if col == target:
                continue
            if stem in re.sub(r"[^a-z0-9]", "", col.lower()):
                hits.append(col)
        return [
            self.issue(
                "leakage.name_echo", f"Column '{col}' is named after the target",
                severity=Severity.WARNING, category=Category.LEAKAGE, confidence=Confidence.SUSPECTED,
                description=f"The name '{col}' contains the target name '{target}'.",
                why="Columns named after the target are often derived from it (an encoded copy, a "
                "probability from an earlier model, or a date recorded when the outcome happened).",
                suggestion=f"Check how '{col}' is produced before using it as a feature.",
                columns=[col, target],
            )
            for col in hits
        ]

    def _sorted_by_target(self, ctx: SplitContext) -> list[Issue]:
        target = ctx.df[ctx.target].dropna()  # type: ignore[index]
        n = len(target)
        classes = target.nunique()
        if n < 50 or classes < 2 or classes > 50:
            return []
        as_str = target.astype(str)
        changes = int((as_str != as_str.shift()).sum()) - 1
        if changes <= classes * 2:
            return [self.issue(
                "leakage.sorted_by_target", "Rows are sorted by the target",
                severity=Severity.WARNING, category=Category.LEAKAGE,
                description=f"The {classes} classes of '{ctx.target}' appear in long contiguous blocks "
                f"(the label changes only {changes} times across {n:,} rows).",
                why="Splitting sorted data by position (e.g. the first 80% for training) puts whole "
                "classes in one split, and time-series-style splits become meaningless.",
                suggestion="Shuffle the rows, or use a stratified random split.",
                fix_code="df = df.sample(frac=1, random_state=0).reset_index(drop=True)",
                columns=[str(ctx.target)],
            )]
        return []
