"""Class balance of the target column."""

from __future__ import annotations

from collections.abc import Mapping

from .._utils import col_list, pct
from ..config import Thresholds
from ..models import Category, Issue, Severity
from .base import Detector, SplitContext, register

WHY_IMBALANCE = (
    "With imbalanced classes a model can score high accuracy by always predicting the majority "
    "class, and it gets few examples to learn the minority classes from — often the ones you care about."
)


def label_issues(
    detector: Detector,
    counts: Mapping[str, int],
    thresholds: Thresholds,
    *,
    target_name: str = "target",
    columns: list[str] | None = None,
    unit: str = "rows",
) -> list[Issue]:
    """Shared imbalance logic for tabular targets, image folders and PyTorch labels."""
    counts = {str(k): int(v) for k, v in counts.items() if v > 0}
    if not counts:
        return []
    total = sum(counts.values())
    issues: list[Issue] = []
    if len(counts) == 1:
        only = next(iter(counts))
        return [detector.issue(
            "imbalance.single_class", f"The {target_name} has only one class",
            severity=Severity.CRITICAL, category=Category.BALANCE,
            description=f"Every labeled example belongs to class {only!r}.",
            why="A classifier cannot learn to tell classes apart from a single class.",
            suggestion="Check that the labels were exported correctly and that you are not "
            "looking at a filtered subset.",
            columns=columns,
        )]
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    (major, n_major), (minor, n_minor) = ordered[0], ordered[-1]
    ratio = n_major / n_minor
    if ratio >= thresholds.imbalance_warning:
        severity = Severity.CRITICAL if ratio >= thresholds.imbalance_critical else Severity.WARNING
        issues.append(detector.issue(
            "imbalance.ratio", f"Classes are imbalanced {ratio:,.0f}:1",
            severity=severity, category=Category.BALANCE,
            description=(
                f"The largest class {major!r} has {n_major:,} {unit} ({pct(n_major / total)}); "
                f"the smallest, {minor!r}, has {n_minor:,} ({pct(n_minor / total)})."
            ),
            why=WHY_IMBALANCE,
            suggestion="Use a stratified split, report per-class precision/recall or PR-AUC instead "
            "of accuracy, and consider class weights or resampling.",
            fix_code=(
                "from sklearn.model_selection import train_test_split\n"
                "train, test = train_test_split(df, stratify=df[TARGET], test_size=0.2, random_state=0)\n"
                "# and e.g. LogisticRegression(class_weight='balanced')"
            ).replace("TARGET", repr(columns[0]) if columns else "'target'"),
            columns=columns,
            details={"ratio": ratio, "counts": dict(ordered[:50])},
        ))
    rare = [k for k, v in ordered if v < thresholds.min_class_samples]
    if rare:
        issues.append(detector.issue(
            "imbalance.rare_classes",
            f"{len(rare)} class{'es' if len(rare) != 1 else ''} with fewer than "
            f"{thresholds.min_class_samples} {unit}",
            severity=Severity.WARNING, category=Category.BALANCE,
            description=f"Classes {col_list(rare)} have very few examples "
            f"({', '.join(f'{k}: {counts[k]}' for k in rare[:5])}).",
            why="Classes this small cannot be learned reliably, and stratified splitting or "
            "cross-validation fails when a class has fewer members than folds.",
            suggestion="Collect more examples, merge rare classes into 'other', or drop them.",
            columns=columns,
            details={k: counts[k] for k in rare[:50]},
        ))
    return issues


@register
class ImbalanceDetector(Detector):
    name = "imbalance"
    description = "Class imbalance and rare classes in the target column."

    def skip_reason(self, ctx: SplitContext) -> str | None:
        if not ctx.target or ctx.target not in ctx.df.columns:
            return "no target column"
        prof = ctx.col(ctx.target)
        if prof and prof.kind == "numeric" and prof.unique > 20:
            return "target is continuous (regression)"
        if ctx.dataset.is_split and len(ctx.dataset.splits) > 1:
            reference = "train" if "train" in ctx.dataset.splits else next(iter(ctx.dataset.splits))
            if ctx.split != reference:
                return f"class balance is checked on '{reference}'; other splits are compared by split_consistency"
        return None

    def run(self, ctx: SplitContext) -> list[Issue]:
        assert ctx.target
        counts = ctx.df[ctx.target].dropna().astype(str).value_counts()
        if len(counts) > 200:
            return []
        return label_issues(
            self, counts.to_dict(), ctx.config.thresholds,
            target_name=f"target '{ctx.target}'", columns=[ctx.target],
        )
