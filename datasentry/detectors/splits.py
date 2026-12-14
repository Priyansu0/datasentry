"""Cross-split checks: train/test overlap, entity leakage, schema mismatches and split shift."""

from __future__ import annotations

import re

import pandas as pd

from .._utils import col_list, pct, plural
from ..core.stats import categorical_psi, drift_level, numeric_psi, row_hashes
from ..models import Category, Confidence, Issue, Severity
from .base import DatasetContext, Detector, register

WHY_OVERLAP = (
    "Rows that appear in both training and evaluation data are memorised rather than predicted, "
    "so the evaluation score overstates how well the model will do on genuinely new data."
)


def _reference_split(splits: dict[str, pd.DataFrame]) -> str:
    return "train" if "train" in splits else next(iter(splits))


@register
class SplitLeakageDetector(Detector):
    name = "split_leakage"
    scope = "dataset"
    description = "Rows, entities or near-identical records shared between train/validation/test splits."

    def skip_reason(self, ctx: DatasetContext) -> str | None:
        if not ctx.dataset.is_split or len(ctx.dataset.splits) < 2:
            return "dataset has no train/validation/test splits"
        return None

    def run(self, ctx: DatasetContext) -> list[Issue]:
        splits = ctx.dataset.splits
        ref_name = _reference_split(splits)
        ref = splits[ref_name]
        issues: list[Issue] = []
        for name, df in splits.items():
            if name == ref_name or df.empty or ref.empty:
                continue
            common = [c for c in df.columns if c in ref.columns]
            if not common:
                continue
            # Exact row overlap
            ref_hash = set(row_hashes(ref, common))
            other_hash = row_hashes(df, common)
            exact = other_hash.isin(ref_hash)
            n_exact = int(exact.sum())
            if n_exact:
                issues.append(self.issue(
                    "leakage.split_overlap",
                    f"{plural(n_exact, 'row')} of '{name}' also {'appears' if n_exact == 1 else 'appear'} in '{ref_name}'",
                    severity=Severity.CRITICAL, category=Category.LEAKAGE,
                    description=f"{n_exact:,} of {len(df):,} rows in '{name}' ({pct(n_exact / len(df))}) "
                    f"are exact copies of rows in '{ref_name}'.",
                    why=WHY_OVERLAP,
                    suggestion=f"Remove the overlapping rows from '{name}', and deduplicate before splitting in future.",
                    fix_code=(
                        f"merged = {name}.merge({ref_name}.drop_duplicates(), how='left', indicator=True)\n"
                        f"{name} = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')"
                    ),
                    split=name, affected_rows=n_exact, affected_fraction=n_exact / len(df),
                    example_rows=list(df.index[exact.to_numpy()][:5]),
                ))
            # Same features, different label
            features = [c for c in common if c != ctx.target and c not in ctx.id_columns]
            if ctx.target and ctx.target in common and features and len(features) < len(common):
                ref_f = set(row_hashes(ref, features))
                same_features = row_hashes(df, features).isin(ref_f) & ~exact
                n_feat = int(same_features.sum())
                if n_feat:
                    issues.append(self.issue(
                        "leakage.split_feature_overlap",
                        f"{plural(n_feat, 'row')} of '{name}' match '{ref_name}' rows on every feature",
                        severity=Severity.WARNING, category=Category.LEAKAGE,
                        description=f"{n_feat:,} rows in '{name}' have the same feature values as a row "
                        f"in '{ref_name}' but a different '{ctx.target}' (or ID).",
                        why=WHY_OVERLAP + " When the labels disagree, it is also a sign of label noise.",
                        suggestion="Deduplicate on the feature columns before splitting.",
                        split=name, affected_rows=n_feat, affected_fraction=n_feat / len(df),
                    ))
            # Entity overlap through identifier columns
            for col in ctx.id_columns:
                if col not in common:
                    continue
                shared = set(df[col].dropna().astype(str)) & set(ref[col].dropna().astype(str))
                if shared:
                    rows = int(df[col].astype(str).isin(shared).sum())
                    issues.append(self.issue(
                        "leakage.entity_overlap",
                        f"{plural(len(shared), 'ID')} in '{col}' appear in both '{ref_name}' and '{name}'",
                        severity=Severity.WARNING, category=Category.LEAKAGE, confidence=Confidence.SUSPECTED,
                        description=f"{len(shared):,} values of '{col}' occur in both splits "
                        f"({rows:,} rows of '{name}').",
                        why="When the same customer, patient or device is in both splits, the model can "
                        "recognise the entity instead of generalising — evaluation looks better than reality.",
                        suggestion=f"Split by '{col}' so every entity lives in exactly one split.",
                        fix_code=(
                            "from sklearn.model_selection import GroupShuffleSplit\n"
                            f"gss = GroupShuffleSplit(test_size=0.2, random_state=0)\n"
                            f"train_idx, test_idx = next(gss.split(df, groups=df[{col!r}]))"
                        ),
                        columns=[col], split=name, affected_rows=rows, affected_fraction=rows / len(df),
                        examples=sorted(shared)[:5],
                    ))
            issues.extend(self._temporal(ctx, ref_name, ref, name, df))
        return issues

    def _temporal(self, ctx, ref_name, ref, name, df) -> list[Issue]:  # noqa: ANN001
        if name != "test" or ref_name != "train":
            return []
        out = []
        for col in df.columns:
            prof = ctx.profiles[name].column(col)
            if prof is None or prof.kind != "datetime" or col not in ref.columns:
                continue
            if not re.search(r"date|time|day|month|year|created|updated|_at$", col.lower()):
                continue
            tr = pd.to_datetime(ref[col], errors="coerce", format="mixed").dropna()
            te = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()
            if tr.empty or te.empty:
                continue
            earlier = int((te < tr.max()).sum())
            frac = earlier / len(te)
            if frac >= 0.2:
                out.append(self.issue(
                    "leakage.temporal_overlap", f"Test period overlaps the training period ('{col}')",
                    severity=Severity.INFO, category=Category.LEAKAGE, confidence=Confidence.SUSPECTED,
                    description=f"{pct(frac)} of test rows are dated before the latest training row "
                    f"({tr.max():%Y-%m-%d}).",
                    why="If the model will be used to predict the future, training on data from after "
                    "some test examples lets it peek at information it will not have in production.",
                    suggestion=f"If this is a forecasting problem, split by '{col}' (train on the past, test on the future).",
                    columns=[col], split=name, affected_rows=earlier, affected_fraction=frac,
                ))
        return out


@register
class SplitConsistencyDetector(Detector):
    name = "split_consistency"
    scope = "dataset"
    description = "Schema differences, unseen categories, and label or feature shift between splits."

    def skip_reason(self, ctx: DatasetContext) -> str | None:
        if not ctx.dataset.is_split or len(ctx.dataset.splits) < 2:
            return "dataset has no train/validation/test splits"
        return None

    def run(self, ctx: DatasetContext) -> list[Issue]:
        splits = ctx.dataset.splits
        ref_name = _reference_split(splits)
        ref = splits[ref_name]
        ref_prof = ctx.profiles[ref_name]
        t = ctx.config.thresholds
        issues: list[Issue] = []
        for name, df in splits.items():
            if name == ref_name:
                continue
            missing = [c for c in ref.columns if c not in df.columns and c != ctx.target]
            extra = [c for c in df.columns if c not in ref.columns]
            if missing or extra:
                parts = []
                if missing:
                    parts.append(f"missing {col_list(missing)}")
                if extra:
                    parts.append(f"has extra {col_list(extra)}")
                issues.append(self.issue(
                    "splits.schema_mismatch", f"'{name}' has different columns from '{ref_name}'",
                    severity=Severity.CRITICAL if missing else Severity.WARNING,
                    category=Category.CONSISTENCY,
                    description=f"Compared with '{ref_name}', '{name}' is " + " and ".join(parts) + ".",
                    why="A model trained on one set of columns cannot be applied to data with a different set.",
                    suggestion="Make every split share the same columns in the same order.",
                    columns=missing + extra, split=name,
                ))
            prof = ctx.profiles[name]
            kind_changes = []
            shifted = []
            for col in [c for c in df.columns if c in ref.columns]:
                a, b = ref_prof.column(col), prof.column(col)
                if a is None or b is None or "empty" in (a.kind, b.kind):
                    continue
                if a.kind != b.kind and {a.kind, b.kind} != {"id", "numeric"}:
                    kind_changes.append(f"'{col}' ({a.kind} → {b.kind})")
                    continue
                if a.kind == "categorical" and col != ctx.target:
                    seen = set(ref[col].dropna().astype(str))
                    vals = df[col].dropna().astype(str)
                    unseen_mask = ~vals.isin(seen)
                    unseen = int(unseen_mask.sum())
                    if unseen and len(vals):
                        frac = unseen / len(df)
                        issues.append(self.issue(
                            "splits.unseen_categories", f"'{col}' has categories in '{name}' never seen in '{ref_name}'",
                            severity=Severity.WARNING if frac >= 0.01 else Severity.INFO,
                            category=Category.CONSISTENCY,
                            description=f"{unseen:,} rows of '{name}' ({pct(frac)}) use "
                            f"{plural(vals[unseen_mask].nunique(), 'value')} of '{col}' that do not occur in '{ref_name}', "
                            f"e.g. {', '.join(repr(v) for v in vals[unseen_mask].unique()[:3])}.",
                            why="Encoders fitted on training data either crash on unseen categories or map "
                            "them all to one bucket, so the model has no information about them.",
                            suggestion="Use an encoder that handles unknown values, and check whether the "
                            "split was made correctly.",
                            fix_code="OneHotEncoder(handle_unknown='ignore')",
                            columns=[col], split=name, affected_rows=unseen, affected_fraction=frac,
                        ))
                if col == ctx.target or a.kind not in ("numeric", "categorical", "boolean"):
                    continue
                psi = numeric_psi(ref[col], df[col]) if a.kind == "numeric" else categorical_psi(ref[col], df[col])
                if drift_level(psi, t.drift_psi_moderate, t.drift_psi_significant) == "significant":
                    shifted.append((col, psi))
            if kind_changes:
                issues.append(self.issue(
                    "splits.type_mismatch", f"Column types differ between '{ref_name}' and '{name}'",
                    severity=Severity.WARNING, category=Category.CONSISTENCY,
                    description="Changed: " + ", ".join(kind_changes[:8]) + ".",
                    why="The same column parsed differently in each split usually means bad values in one "
                    "of them (e.g. text in a numeric column).",
                    suggestion="Fix the parsing so every split has the same column types.",
                    columns=[k.split("'")[1] for k in kind_changes], split=name,
                ))
            if shifted:
                shifted.sort(key=lambda x: -x[1])
                cols = [c for c, _ in shifted]
                issues.append(self.issue(
                    "splits.feature_shift", f"{plural(len(cols), 'feature')} distributed differently in '{name}'",
                    severity=Severity.WARNING, category=Category.CONSISTENCY, confidence=Confidence.SUSPECTED,
                    description=f"{col_list(cols)} differ significantly between '{ref_name}' and '{name}' "
                    f"(PSI ≥ {t.drift_psi_significant:g}; largest {shifted[0][1]:.2f} for '{cols[0]}').",
                    why="If evaluation data is distributed differently from training data, either the split "
                    "was not random or the evaluation measures performance on a different population.",
                    suggestion="If the split should be random, re-split with shuffling. If the shift is "
                    "intentional (e.g. a later time period), treat the score as an out-of-distribution estimate.",
                    columns=cols, split=name, details={c: round(p, 4) for c, p in shifted},
                ))
            if ctx.target and ctx.target in df.columns and ctx.target in ref.columns:
                t_prof = ref_prof.column(ctx.target)
                if t_prof and not (t_prof.kind == "numeric" and t_prof.unique > 20):
                    psi = categorical_psi(ref[ctx.target], df[ctx.target])
                    if psi >= t.drift_psi_moderate:
                        old = ref[ctx.target].astype(str).value_counts(normalize=True)
                        new = df[ctx.target].astype(str).value_counts(normalize=True)
                        moved = (new.reindex(old.index.union(new.index), fill_value=0)
                                 - old.reindex(old.index.union(new.index), fill_value=0)).abs().sort_values()
                        top = moved.index[-1]
                        issues.append(self.issue(
                            "splits.label_shift", f"Label distribution in '{name}' differs from '{ref_name}'",
                            severity=Severity.WARNING, category=Category.BALANCE,
                            description=f"Class proportions of '{ctx.target}' shift between splits (PSI {psi:.2f}); "
                            f"class {top!r} is {pct(old.get(top, 0))} of '{ref_name}' but {pct(new.get(top, 0))} of '{name}'.",
                            why="Metrics computed on a split with different class proportions do not reflect "
                            "performance on the training distribution, and thresholds tuned on one split mis-fire on the other.",
                            suggestion="Use a stratified split.",
                            columns=[ctx.target], split=name, details={"psi": psi},
                        ))
        return issues
