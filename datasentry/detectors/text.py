"""Checks for text columns and LLM fine-tuning data.

* ``TextQualityDetector``: near-duplicate texts, leftover HTML, broken encoding,
  near-empty and extremely long texts.
* ``ChatFormatDetector``: chat datasets in the OpenAI ``messages`` or ShareGPT
  ``conversations`` format.
* ``TextOverlapDetector``: the same text (ignoring case and punctuation) in
  training and evaluation splits.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pandas as pd

from .._utils import agree, pct, plural
from ..core.stats import row_hashes
from ..models import Category, Issue, Severity
from .base import DatasetContext, Detector, SplitContext, register

HTML = r"<(?:/?(?:p|div|span|br|a|b|i|li|ul|ol|table|tr|td|h[1-6]|img|strong|em|script|style)\b[^>]*)>|&(?:amp|lt|gt|quot|nbsp|#\d{2,5});"
MOJIBAKE = r"Ã[\x80-\xbf]|â€[\x80-\xbf™œ\x9d]|Â[\xa0-\xbf]|�"
VALID_ROLES = {"system", "user", "assistant", "tool", "function", "developer"}
SHAREGPT_ROLES = {"human": "user", "gpt": "assistant", "system": "system", "tool": "tool",
                  "function_call": "assistant", "observation": "tool", "user": "user", "assistant": "assistant"}


def normalize_text(s: pd.Series) -> pd.Series:
    """Lower-case, drop punctuation and collapse whitespace."""
    return (
        s.astype(str).str.lower()
        .str.replace(r"[^\w\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def text_columns(ctx: SplitContext | DatasetContext, split: str | None = None) -> list[str]:
    profile = ctx.profile if isinstance(ctx, SplitContext) else ctx.profiles.get(split or "")
    if profile is None:
        return []
    return [c.name for c in profile.column_profiles if c.kind == "text"]


@register
class TextQualityDetector(Detector):
    name = "text_quality"
    description = "Near-duplicate texts, leftover HTML, broken encoding, near-empty and extremely long texts."

    def skip_reason(self, ctx: SplitContext) -> str | None:
        return None if text_columns(ctx) else "no free-text columns"

    def run(self, ctx: SplitContext) -> list[Issue]:
        issues: list[Issue] = []
        for col in text_columns(ctx):
            raw = ctx.df[col].dropna()
            raw = raw[raw.map(lambda v: isinstance(v, str))]
            if len(raw) < 20:
                continue
            issues.extend(self._duplicates(ctx, col))
            issues.extend(self._patterns(ctx, col, raw))
            issues.extend(self._lengths(ctx, col, raw))
        return issues

    def _duplicates(self, ctx: SplitContext, col: str) -> list[Issue]:
        # Ignore rows that are complete duplicates: duplicates.rows reports those.
        df = ctx.df.loc[~ctx.df.duplicated()]
        texts = df[col].dropna()
        texts = texts[texts.map(lambda v: isinstance(v, str))]
        norm = normalize_text(texts)
        norm = norm[norm.str.len() > 0]
        dup = norm.duplicated()
        n = int(dup.sum())
        if n < 3 or n / len(norm) < 0.01:
            return []
        exact = int(texts.loc[norm.index].duplicated().sum())
        example = texts.loc[norm[norm == norm[dup].iloc[0]].index[:2]].tolist()
        return [self.issue(
            "text.duplicates", f"{plural(n, 'text')} in '{col}' {agree(n, 'is', 'are')} repeated",
            severity=Severity.WARNING, category=Category.UNIQUENESS,
            description=(
                f"{n:,} values of '{col}' ({pct(n / len(norm))}) repeat an earlier text"
                + (f"; {n - exact:,} of them differ only in case, spacing or punctuation" if n > exact else "")
                + f". Example: {example[0][:80]!r}."
            ),
            why="Repeated texts are over-weighted in training, and language models memorise them. "
            "If copies land in both train and test, scores are inflated.",
            suggestion="Deduplicate on a normalised form of the text.",
            fix_code=(
                f"key = df[{col!r}].str.lower().str.replace(r'[^\\w\\s]', ' ', regex=True)"
                ".str.split().str.join(' ')\n"
                "df = df[~key.duplicated() | key.isna()]"
            ),
            columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
        )]

    def _patterns(self, ctx: SplitContext, col: str, raw: pd.Series) -> list[Issue]:
        issues = []
        html = raw.str.contains(HTML, regex=True, case=False)
        n = int(html.sum())
        if n >= 3 and n / len(raw) >= 0.01:
            issues.append(self.issue(
                "text.html", f"{plural(n, 'text')} in '{col}' {agree(n, 'contains', 'contain')} HTML",
                severity=Severity.WARNING, category=Category.VALIDITY,
                description=f"{pct(n / len(raw))} of values in '{col}' contain HTML tags or entities "
                f"such as <br> or &amp;. Example: {raw[html].iloc[0][:80]!r}.",
                why="Markup left over from scraping is noise the model learns to reproduce.",
                suggestion="Strip the markup and unescape entities.",
                fix_code=(
                    "import html\n"
                    f"df[{col!r}] = df[{col!r}].str.replace(r'<[^>]+>', ' ', regex=True).map(\n"
                    "    lambda v: html.unescape(v) if isinstance(v, str) else v)"
                ),
                columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            ))
        broken = raw.str.contains(MOJIBAKE, regex=True)
        n = int(broken.sum())
        if n >= 3 and n / len(raw) >= 0.005:
            issues.append(self.issue(
                "text.encoding", f"{plural(n, 'text')} in '{col}' {agree(n, 'has', 'have')} broken characters",
                severity=Severity.WARNING, category=Category.VALIDITY,
                description=f"{n:,} values in '{col}' contain garbled sequences such as 'Ã©' or 'â€™', "
                f"the result of decoding UTF-8 text with the wrong encoding. "
                f"Example: {raw[broken].iloc[0][:80]!r}.",
                why="Garbled characters split words into tokens the model never sees elsewhere, "
                "and models trained on them reproduce the garbage.",
                suggestion="Re-read the source with the right encoding, or repair the text with the "
                "ftfy library.",
                fix_code=f"import ftfy  # pip install ftfy\ndf[{col!r}] = df[{col!r}].map(ftfy.fix_text)",
                columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            ))
        return issues

    def _lengths(self, ctx: SplitContext, col: str, raw: pd.Series) -> list[Issue]:
        issues = []
        lengths = raw.str.strip().str.len()
        short = lengths < 3
        n = int(short.sum())
        if n >= 3 and n / len(raw) >= 0.01:
            issues.append(self.issue(
                "text.too_short", f"{plural(n, 'text')} in '{col}' {agree(n, 'is', 'are')} almost empty",
                severity=Severity.WARNING, category=Category.COMPLETENESS,
                description=f"{n:,} values in '{col}' have fewer than 3 characters, "
                f"e.g. {raw[short].head(3).tolist()!r}.",
                why="Near-empty texts carry no signal and usually mean a failed scrape or export.",
                suggestion="Remove these rows or recover the text from the source.",
                fix_code=f"df = df[df[{col!r}].str.strip().str.len() >= 3]",
                columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            ))
        median = float(lengths.median())
        limit = max(20 * median, 5000)
        long = lengths > limit
        n = int(long.sum())
        if n:
            issues.append(self.issue(
                "text.too_long", f"{plural(n, 'text')} in '{col}' {agree(n, 'is', 'are')} extremely long",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"{n:,} values in '{col}' are longer than {int(limit):,} characters "
                f"(the median is {int(median):,}); the longest has {int(lengths.max()):,}.",
                why="Very long texts are truncated by most models' context windows, and are often "
                "several documents accidentally concatenated.",
                suggestion="Check these rows; split or truncate them deliberately.",
                fix_code=f"long_rows = df[df[{col!r}].str.len() > {int(limit)}]",
                columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            ))
        return issues


def _as_messages(value: Any) -> list[dict] | None:
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if not isinstance(value, list) or not value or not all(isinstance(m, dict) for m in value):
        return None
    out = []
    for m in value:
        if "role" in m:
            out.append({"role": str(m.get("role")), "content": m.get("content")})
        elif "from" in m:
            role = str(m.get("from"))
            out.append({"role": SHAREGPT_ROLES.get(role, role), "content": m.get("value")})
        else:
            return None
    return out


def chat_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        sample = df[col].dropna().head(200)
        if len(sample) and sample.map(_as_messages).notna().mean() >= 0.9:
            cols.append(str(col))
    return cols


@register
class ChatFormatDetector(Detector):
    name = "chat_format"
    description = "Chat fine-tuning data: empty messages, invalid roles, missing assistant replies, turn order, duplicate conversations."

    def skip_reason(self, ctx: SplitContext) -> str | None:
        return None if chat_columns(ctx.df) else "no chat-format column"

    def run(self, ctx: SplitContext) -> list[Issue]:
        issues: list[Issue] = []
        for col in chat_columns(ctx.df):
            convs = ctx.df[col].map(_as_messages)
            problems: dict[str, list] = {k: [] for k in ("unparsed", "empty", "roles", "no_reply", "last", "order")}
            bad_roles: Counter[str] = Counter()
            for idx, conv in convs.items():
                if conv is None:
                    if ctx.df.at[idx, col] is not None and not (
                        isinstance(ctx.df.at[idx, col], float) and pd.isna(ctx.df.at[idx, col])
                    ):
                        problems["unparsed"].append(idx)
                    continue
                roles = [m["role"] for m in conv]
                if any(not isinstance(m["content"], str) or not m["content"].strip() for m in conv
                       if m["role"] != "assistant" or m["content"] is not None):
                    problems["empty"].append(idx)
                wrong = [r for r in roles if r not in VALID_ROLES]
                if wrong:
                    problems["roles"].append(idx)
                    bad_roles.update(wrong)
                if "assistant" not in roles:
                    problems["no_reply"].append(idx)
                elif roles[-1] != "assistant":
                    problems["last"].append(idx)
                talk = [r for r in roles if r in ("user", "assistant")]
                if any(a == b for a, b in zip(talk, talk[1:], strict=False)):
                    problems["order"].append(idx)
            issues.extend(self._report(ctx, col, problems, bad_roles))
            # Whole-row copies are already reported by duplicates.rows.
            unique_rows = ~row_hashes(ctx.df).duplicated().to_numpy()
            keys = convs[unique_rows].dropna().map(lambda c: json.dumps(c, sort_keys=True, default=str))
            n = int(keys.duplicated().sum())
            if n:
                issues.append(self.issue(
                    "chat.duplicates", f"{plural(n, 'conversation')} in '{col}' {agree(n, 'is a duplicate', 'are duplicates')}",
                    severity=Severity.WARNING, category=Category.UNIQUENESS,
                    description=f"{n:,} conversations are exact copies of an earlier one.",
                    why="Duplicated examples are memorised and over-weighted during fine-tuning.",
                    suggestion="Remove the copies.",
                    fix_code=f"df = df[~df[{col!r}].map(lambda c: json.dumps(c, sort_keys=True)).duplicated()]",
                    columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
                ))
        return issues

    def _report(self, ctx: SplitContext, col: str, problems: dict[str, list], bad_roles: Counter) -> list[Issue]:
        specs = {
            "unparsed": ("chat.unparsed", "{n} in '{col}' {are} not valid", Severity.WARNING,
                         "These values are not a list of messages with a role and content.",
                         "Fix or drop these rows; most fine-tuning APIs reject the whole file otherwise."),
            "empty": ("chat.empty_message", "{n} in '{col}' {contain} an empty message", Severity.WARNING,
                      "At least one message has no text.",
                      "Drop these conversations or fill in the missing turns."),
            "roles": ("chat.invalid_role", "{n} in '{col}' {use} unknown roles", Severity.WARNING,
                      "Roles seen: " + ", ".join(repr(r) for r, _ in bad_roles.most_common(5))
                      + f". Valid roles are {', '.join(sorted(VALID_ROLES))}.",
                      "Map the roles to user / assistant / system."),
            "no_reply": ("chat.no_assistant_reply", "{n} in '{col}' {have} no assistant reply", Severity.CRITICAL,
                         "Without an assistant message there is nothing for the model to learn from.",
                         "Remove these conversations or add the missing replies."),
            "last": ("chat.ends_with_user", "{n} in '{col}' {do} not end with an assistant reply", Severity.WARNING,
                     "The final message is not from the assistant, so the last turn is never trained on.",
                     "End each training conversation with the reply you want the model to learn."),
            "order": ("chat.turn_order", "{n} in '{col}' {have} two user or assistant turns in a row", Severity.INFO,
                      "User and assistant messages are expected to alternate.",
                      "Merge consecutive turns from the same role."),
        }
        issues = []
        for key, rows in problems.items():
            if not rows:
                continue
            code, title, severity, description, suggestion = specs[key]
            n = len(rows)
            issues.append(self.issue(
                code, title.format(
                    n=plural(n, "conversation"), col=col, are=agree(n, "is", "are"),
                    contain=agree(n, "contains", "contain"), use=agree(n, "uses", "use"),
                    have=agree(n, "has", "have"), do=agree(n, "does", "do"),
                ),
                severity=severity, category=Category.VALIDITY,
                description=f"{n:,} conversations ({pct(n / ctx.n)}). {description}",
                why="Malformed conversations are rejected by fine-tuning APIs or silently teach the model "
                "the wrong format.",
                suggestion=suggestion, fix_code=f"bad_rows = df.loc[{[_py(r) for r in rows[:10]]!r}]",
                columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
                example_rows=[_py(r) for r in rows[:10]],
            ))
        return issues


def _py(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v


@register
class TextOverlapDetector(Detector):
    name = "text_overlap"
    scope = "dataset"
    description = "The same text (ignoring case and punctuation) in training and evaluation splits."

    def skip_reason(self, ctx: DatasetContext) -> str | None:
        if not ctx.dataset.is_split or len(ctx.dataset.splits) < 2:
            return "dataset has no train/validation/test splits"
        return None

    def run(self, ctx: DatasetContext) -> list[Issue]:
        splits = ctx.dataset.splits
        ref_name = "train" if "train" in splits else next(iter(splits))
        ref = splits[ref_name]
        cols = [c for c in text_columns(ctx, ref_name) if c != ctx.target]
        cols += [c for c in chat_columns(ref) if c not in cols]
        issues = []
        for name, df in splits.items():
            if name == ref_name:
                continue
            common_rows = set(row_hashes(ref, [c for c in df.columns if c in ref.columns]))
            whole_row = row_hashes(df, [c for c in df.columns if c in ref.columns]).isin(common_rows)
            for col in cols:
                if col not in df.columns:
                    continue
                to_key = (lambda s: s.map(lambda v: json.dumps(v, sort_keys=True, default=str))) \
                    if col in chat_columns(ref) else normalize_text
                ref_keys = set(to_key(ref[col].dropna()))
                keys = to_key(df[col].dropna())
                hit = keys.isin(ref_keys) & ~whole_row.loc[keys.index].to_numpy()
                n = int(hit.sum())
                if not n:
                    continue
                issues.append(self.issue(
                    "leakage.text_overlap", f"{plural(n, 'text')} in '{name}' also {agree(n, 'appears', 'appear')} in '{ref_name}'",
                    severity=Severity.CRITICAL, category=Category.LEAKAGE,
                    description=(
                        f"{n:,} values of '{col}' in '{name}' ({pct(n / len(df))}) match a text in "
                        f"'{ref_name}' after ignoring case, spacing and punctuation, although the rows "
                        "differ in other columns."
                    ),
                    why="The model has seen these texts during training, so evaluation on them "
                    "measures memorisation, not generalisation. This is the most common form of "
                    "benchmark contamination in LLM evaluation.",
                    suggestion=f"Remove the overlapping texts from '{name}'.",
                    fix_code=(
                        "norm = lambda s: s.str.lower().str.replace(r'[^\\w\\s]', ' ', regex=True)"
                        ".str.split().str.join(' ')\n"
                        f"{name} = {name}[~norm({name}[{col!r}]).isin(set(norm({ref_name}[{col!r}])))]"
                    ),
                    columns=[col], split=name, affected_rows=n, affected_fraction=n / len(df),
                ))
        return issues
