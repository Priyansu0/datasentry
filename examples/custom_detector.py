"""Add your own check. It runs alongside the built-in detectors."""

from pathlib import Path

import datasentry
from datasentry import Detector, register
from datasentry.models import Category, Confidence, Severity

DATA = Path(__file__).parent / "data"


@register
class NegativeSpend(Detector):
    name = "negative_spend"
    description = "Spend columns must not be negative."
    scope = "split"

    def run(self, ctx):
        issues = []
        for col in ctx.df.columns:
            if "spend" not in col or ctx.kind(col) != "numeric":
                continue
            bad = int((ctx.df[col] < 0).sum())
            if bad:
                issues.append(
                    self.issue(
                        "custom.negative_spend",
                        f"'{col}' has {bad} negative values",
                        severity=Severity.WARNING,
                        category=Category.VALIDITY,
                        confidence=Confidence.CONFIRMED,
                        description=f"{bad} rows have a negative value in '{col}'.",
                        why="Spend cannot be negative; these rows are probably refunds or errors.",
                        suggestion="Check the source system, or set these values to missing.",
                        fix_code=f"df.loc[df[{col!r}] < 0, {col!r}] = None",
                        columns=[col],
                        affected_rows=bad,
                        affected_fraction=bad / ctx.n,
                    )
                )
        return issues


import pandas as pd  # noqa: E402

df = pd.read_csv(DATA / "customers.csv")
df.loc[:4, "monthly_spend"] = -10  # plant a problem

report = datasentry.inspect(df, target="churned")
for issue in report.issues:
    if issue.detector == "negative_spend":
        print(issue.title, "->", issue.suggestion)
