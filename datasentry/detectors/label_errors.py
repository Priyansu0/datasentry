"""Find individual rows that are probably mislabelled.

For every row we look at its nearest neighbours in feature space. If almost
none of them share the row's label, and nearly all of them agree on a
different one, the label is suspect. Neighbour votes are divided by each
class's frequency, so rows of a rare class are not flagged just for being rare.

The check only reports anything when the features predict the label well
(balanced accuracy of at least 75% for the neighbour vote). Otherwise
disagreement says more about weak features than about wrong labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._utils import pct, plural
from ..core.stats import purity
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register

K = 10
MAX_ROWS = 4000
MIN_ACCURACY = 0.75
MAX_FLAG_SHARE = 0.10
MIN_CLASS_RECALL = 0.85


def _relevance(s: pd.Series, labels: pd.Series, n_classes: int) -> float:
    """How much better than chance one feature alone predicts the label (0 to 1)."""
    score = purity(s, labels)
    if score is None:
        return 0.0
    chance = 1 / n_classes
    return max(0.0, (score[0] - chance) / (1 - chance))


def _features(df: pd.DataFrame, ctx: SplitContext, n_classes: int) -> np.ndarray | None:
    """Scaled feature matrix, each feature weighted by how well it predicts the label.

    Weighting keeps irrelevant columns from drowning out the informative ones in
    the distance, a simple form of metric learning.
    """
    blocks: list[np.ndarray] = []
    labels = df[ctx.target]
    for col in ctx.feature_columns():
        kind = ctx.kind(col)
        s = df[col]
        weight = _relevance(s, labels, n_classes) if kind in ("numeric", "boolean", "categorical") else 0.0
        if weight < 0.05:
            continue
        if kind in ("numeric", "boolean") and pd.api.types.is_numeric_dtype(s):
            v = s.astype(float).replace([np.inf, -np.inf], np.nan)
            med = v.median()
            if pd.isna(med):
                continue
            q1, q3 = v.quantile([0.25, 0.75])
            scale = (q3 - q1) or v.std() or 1.0
            blocks.append(weight * ((v.fillna(med) - med) / scale).clip(-5, 5).to_numpy()[:, None])
        elif kind == "categorical":
            values = s.astype(str).where(s.notna(), "<missing>")
            top = values.value_counts().index[:30]
            if len(top) < 2:
                continue
            onehot = (values.to_numpy()[:, None] == np.asarray(top)[None, :]).astype(float)
            blocks.append(weight * onehot * 0.7)
    if not blocks:
        return None
    return np.hstack(blocks).astype(np.float32)


def _neighbours(x: np.ndarray, k: int) -> np.ndarray:
    norms = (x * x).sum(1)
    out = np.empty((len(x), k), dtype=np.int64)
    for start in range(0, len(x), 512):
        chunk = x[start:start + 512]
        d2 = norms[start:start + 512, None] + norms[None, :] - 2 * chunk @ x.T
        d2[np.arange(len(chunk)), np.arange(start, start + len(chunk))] = np.inf
        out[start:start + len(chunk)] = np.argpartition(d2, k, axis=1)[:, :k]
    return out


@register
class LabelErrorDetector(Detector):
    name = "label_errors"
    description = "Rows whose label disagrees with almost all of their nearest neighbours (likely mislabelled)."

    def skip_reason(self, ctx: SplitContext) -> str | None:
        if not ctx.target or ctx.target not in ctx.df.columns:
            return "no target column"
        prof = ctx.col(ctx.target)
        if prof and prof.kind == "numeric" and prof.unique > 20:
            return "target is continuous (regression)"
        if ctx.dataset.is_split and len(ctx.dataset.splits) > 1:
            reference = "train" if "train" in ctx.dataset.splits else next(iter(ctx.dataset.splits))
            if ctx.split != reference:
                return f"labels are checked on '{reference}'"
        if ctx.n < 50:
            return "fewer than 50 rows"
        return None

    def run(self, ctx: SplitContext) -> list[Issue]:
        df = ctx.df[ctx.df[ctx.target].notna()]
        if len(df) > MAX_ROWS:
            df = df.sample(MAX_ROWS, random_state=0)
        labels = df[ctx.target].astype(str).to_numpy()
        classes, y = np.unique(labels, return_inverse=True)
        counts = np.bincount(y)
        if not 2 <= len(classes) <= 50 or counts.min() < 5:
            return []
        x = _features(df, ctx, len(classes))
        if x is None:
            return []
        k = min(K, len(df) - 1)
        votes = np.zeros((len(df), len(classes)))
        np.add.at(votes, (np.repeat(np.arange(len(df)), k), y[_neighbours(x, k)].ravel()), 1)
        prior = counts / counts.sum()
        q = (votes / k) / prior
        q /= q.sum(1, keepdims=True)

        predicted = q.argmax(1)
        recalls = [float((predicted[y == c] == c).mean()) for c in range(len(classes))]
        if float(np.mean(recalls)) < MIN_ACCURACY:
            return []  # features do not explain the labels well enough to judge them

        own = q[np.arange(len(df)), y]
        # Only judge rows of classes the neighbour vote recognises reliably; otherwise a
        # hard-but-correct example (e.g. a small fraud) looks like a label error.
        reliable = np.asarray(recalls)[y] >= MIN_CLASS_RECALL
        flagged = np.where(
            reliable & (own < 0.1) & (q.max(1) >= 0.8) & (votes[np.arange(len(df)), y] <= 1)
        )[0]
        if len(flagged) == 0 or len(flagged) / len(df) > MAX_FLAG_SHARE:
            return []
        flagged = flagged[np.argsort(own[flagged])]
        index = df.index.to_numpy()
        rows = [
            {"row": index[i].item() if hasattr(index[i], "item") else index[i],
             "label": str(labels[i]), "suggested": str(classes[predicted[i]]),
             "neighbours_agreeing": int(votes[i, predicted[i]])}
            for i in flagged[:50]
        ]
        sampled = len(df) < int(ctx.df[ctx.target].notna().sum())
        share = len(flagged) / len(df)
        example_rows = [r["row"] for r in rows[:10]]
        first = rows[0]
        return [self.issue(
            "labels.suspected_errors",
            f"{plural(len(flagged), 'row')} may be mislabelled",
            severity=Severity.WARNING, category=Category.VALIDITY, confidence=Confidence.SUSPECTED,
            description=(
                f"{plural(len(flagged), 'row')} ({pct(share)}"
                + (f" of a {len(df):,}-row sample" if sampled else "")
                + f") have a label that almost none of their {k} nearest neighbours share. "
                f"For example row {first['row']!r} is labelled {first['label']!r}, but "
                f"{first['neighbours_agreeing']} of its {k} neighbours are {first['suggested']!r}. "
                f"The neighbour vote predicts labels with {pct(float(np.mean(recalls)))} balanced accuracy."
            ),
            why="Wrong labels teach the model the wrong thing and make test scores unreliable. "
            "Even a few percent of label noise measurably hurts accuracy.",
            suggestion="Review these rows by hand and correct or remove the wrong labels. "
            "Some may be genuine edge cases; DataSentry never changes labels for you.",
            fix_code=f"to_review = df.loc[{example_rows!r}]",
            columns=[ctx.target],
            affected_rows=len(flagged), affected_fraction=share,
            example_rows=example_rows, details={"rows": rows, "balanced_accuracy": float(np.mean(recalls))},
        )]
