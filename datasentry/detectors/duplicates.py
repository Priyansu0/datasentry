"""Duplicates: repeated rows, rows that differ only by ID, conflicting labels, copied columns."""

from __future__ import annotations

import hashlib

import pandas as pd

from .._utils import col_list, pct, plural
from ..core.profiler import safe_duplicated
from ..core.stats import row_hashes
from ..models import Category, Issue, Severity
from .base import Detector, SplitContext, register


def _index_examples(index: pd.Index, limit: int = 5) -> list:
    return [x for x in index[:limit]]


@register
class DuplicatesDetector(Detector):
    name = "duplicates"
    description = "Exact duplicate rows, duplicates hidden by ID columns, conflicting labels, and duplicate columns."

    def run(self, ctx: SplitContext) -> list[Issue]:
        df, n, t = ctx.df, ctx.n, ctx.config.thresholds
        if n < 2:
            return []
        issues: list[Issue] = []

        dup_mask = safe_duplicated(df)
        dups = int(dup_mask.sum())
        if dups and dups / n > t.duplicate_warning:
            frac = dups / n
            issues.append(self.issue(
                "duplicates.rows", f"{plural(dups, 'duplicate row')}",
                severity=Severity.CRITICAL if frac >= t.duplicate_critical else Severity.WARNING,
                category=Category.UNIQUENESS,
                description=f"{dups:,} rows ({pct(frac)}) are exact copies of an earlier row.",
                why="Duplicates give some examples extra weight during training, and when copies "
                "end up in both the training and test sets the model is evaluated on data it has "
                "already seen, which inflates accuracy.",
                suggestion="Remove exact duplicates before splitting the data, unless repeated "
                "rows are genuine independent observations.",
                fix_code="df = df.drop_duplicates()",
                affected_rows=dups, affected_fraction=frac,
                example_rows=_index_examples(df.index[dup_mask]),
            ))

        # Duplicates once identifier columns are ignored
        ids = [c for c in ctx.id_columns if c in df.columns]
        rest = [c for c in df.columns if c not in ids]
        if ids and rest:
            hidden_mask = safe_duplicated(df, subset=rest) & ~dup_mask
            hidden = int(hidden_mask.sum())
            if hidden:
                issues.append(self.issue(
                    "duplicates.ignoring_ids", f"{plural(hidden, 'row')} duplicated apart from their ID",
                    severity=Severity.WARNING, category=Category.UNIQUENESS,
                    description=(
                        f"{hidden:,} rows are identical to another row in every column except "
                        f"{col_list(ids)}."
                    ),
                    why="The same record was probably ingested twice with a new ID, so it is "
                    "counted twice in training and can leak across splits.",
                    suggestion="Deduplicate on the non-ID columns.",
                    fix_code=f"df = df.drop_duplicates(subset=[c for c in df.columns if c not in {ids!r}])",
                    columns=ids, affected_rows=hidden, affected_fraction=hidden / n,
                    example_rows=_index_examples(df.index[hidden_mask]),
                ))

        # Same features, different label
        if ctx.target and ctx.target in df.columns:
            features = [c for c in ctx.feature_columns() if c in df.columns]
            if features:
                labeled = df.dropna(subset=[ctx.target])
                try:
                    keyed = row_hashes(labeled, features)  # vectorised; one 64-bit key per row
                    groups = labeled.groupby(keyed)[ctx.target].nunique()
                    conflicting_keys = groups[groups > 1].index
                    rows = keyed.isin(conflicting_keys)
                    conflicts = int(rows.sum())
                except (TypeError, ValueError):
                    conflicts = 0
                    rows = pd.Series(dtype=bool)
                if conflicts:
                    issues.append(self.issue(
                        "duplicates.conflicting_labels",
                        f"{plural(conflicts, 'row')} with identical features but different labels",
                        severity=Severity.WARNING, category=Category.CONSISTENCY,
                        description=(
                            f"{len(conflicting_keys):,} groups of rows share exactly the same feature values "
                            f"but have different values of '{ctx.target}' ({conflicts:,} rows in total)."
                        ),
                        why="Contradictory examples are a sign of labeling errors or missing features. "
                        "No model can fit them, and they cap the accuracy you can achieve.",
                        suggestion="Review these rows with whoever produced the labels; keep the "
                        "correct label or the majority vote.",
                        fix_code=(
                            "features = [c for c in df.columns if c != TARGET]\n"
                            "df[TARGET] = df.groupby(features)[TARGET].transform(lambda s: s.mode()[0])"
                        ).replace("TARGET", repr(ctx.target)),
                        columns=[ctx.target], affected_rows=conflicts, affected_fraction=conflicts / n,
                        example_rows=_index_examples(labeled.index[rows.to_numpy()]) if conflicts else None,
                    ))

        issues.extend(self._duplicate_columns(ctx))
        return issues

    def _duplicate_columns(self, ctx: SplitContext) -> list[Issue]:
        df = ctx.df
        if df.shape[1] < 2:
            return []
        seen: dict[str, str] = {}
        pairs: list[tuple[str, str]] = []
        for col in df.columns:
            s = df[col]
            if s.isna().all():
                continue
            try:
                hashed = pd.util.hash_pandas_object(s, index=False).to_numpy()
            except TypeError:
                hashed = pd.util.hash_pandas_object(s.astype(str), index=False).to_numpy()
            digest = hashlib.blake2b(hashed.tobytes(), digest_size=16).hexdigest()
            if digest in seen and df[seen[digest]].equals(s):
                pairs.append((seen[digest], str(col)))
            else:
                seen.setdefault(digest, str(col))
        return [
            self.issue(
                "duplicates.columns", f"Column '{b}' is an exact copy of '{a}'",
                severity=Severity.WARNING, category=Category.UNIQUENESS,
                description=f"'{a}' and '{b}' contain identical values in every row.",
                why="A copied column adds no information. If one of them is the target, it is a direct leak.",
                suggestion=f"Drop '{b}'.",
                fix_code=f"df = df.drop(columns=[{b!r}])",
                columns=[a, b],
            )
            for a, b in pairs
        ]
