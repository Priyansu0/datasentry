"""Credentials and confidential material in data.

Finds API keys, access tokens, private keys and passwords stored in a dataset,
and free text marked as confidential. Secrets leak in the same ways personal
data does: a model can memorise and repeat them, and a shared dataset hands
them to everyone who receives it.

Only formats with a recognisable structure are reported as confirmed (an AWS
access key always starts with AKIA or ASIA and has 16 more characters, for
example). ``password=...`` style assignments and confidentiality markers are
heuristics and are reported as suspected. Matched values are always masked.
"""

from __future__ import annotations

import re

import pandas as pd

from .._utils import pct, plural
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register

SAMPLE = 5000

# kind: (label, pattern, confirmed)
SECRETS: dict[str, tuple[str, re.Pattern[str], bool]] = {
    "private_key": ("private keys", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"), True),
    "aws_key": ("AWS access keys", re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"), True),
    "github_token": ("GitHub tokens", re.compile(r"(?<![\w])(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,})(?![\w])"), True),
    "slack_token": ("Slack tokens", re.compile(r"(?<![\w])xox[abposr]-[A-Za-z0-9-]{10,}"), True),
    "stripe_key": ("Stripe secret keys", re.compile(r"(?<![\w])[sr]k_live_[A-Za-z0-9]{20,}"), True),
    "google_key": ("Google API keys", re.compile(r"(?<![\w])AIza[0-9A-Za-z_-]{35}(?![\w-])"), True),
    "jwt": ("JSON web tokens", re.compile(r"(?<![\w-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), True),
    "password": (
        "passwords or keys in assignments",
        re.compile(
            r"(?<![\w])(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[^\s'\",;]{6,}",
            re.IGNORECASE,
        ),
        False,
    ),
}

CONFIDENTIAL = re.compile(
    r"\b(?:strictly confidential|confidential|internal use only|for internal use|internal only|"
    r"do not (?:distribute|share|forward)|proprietary(?: and confidential)?|trade secret|under nda)\b",
    re.IGNORECASE,
)

WHY = (
    "Credentials in a dataset give anyone who receives it access to the systems they unlock, "
    "and a model trained on them can repeat them. Leaked keys are routinely found and abused "
    "within minutes of being published."
)


def mask_secret(value: str) -> str:
    """Show only enough to recognise the kind of secret, e.g. 'AKIA****'."""
    v = str(value)
    if v.startswith("-----BEGIN"):
        return "-----BEGIN PRIVATE KEY----- ****"
    head = re.match(r"(?i)((?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?)", v)
    if head:
        return head.group(1) + "****"
    for prefix in ("AKIA", "ASIA", "github_pat_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "xox", "sk_live_",
                   "rk_live_", "AIza", "eyJ"):
        if v.startswith(prefix):
            return prefix + "****"
    return v[:2] + "****"


def mask_secrets(text: str) -> str:
    """Mask every secret found in ``text``."""
    for _, pattern, _ in SECRETS.values():
        text = pattern.sub(lambda m: mask_secret(m.group(0)) if "****" not in m.group(0) else m.group(0), text)
    return text


def _strings(df: pd.DataFrame, col: str) -> pd.Series | None:
    s = df[col]
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return None
    v = s.dropna()
    if v.empty:
        return None
    v = v.astype(str)
    return v.sample(SAMPLE, random_state=0) if len(v) > SAMPLE else v


@register
class SecretsDetector(Detector):
    name = "secrets"
    description = "Credentials (API keys, tokens, private keys, passwords) and text marked as confidential."

    def run(self, ctx: SplitContext) -> list[Issue]:
        if ctx.n == 0:
            return []
        issues: list[Issue] = []
        for col in map(str, ctx.df.columns):
            values = _strings(ctx.df, col)
            if values is None:
                continue
            found = self._credentials(ctx, col, values)
            if found:
                issues.append(found)
            marked = self._confidential(ctx, col, values)
            if marked:
                issues.append(marked)
        return issues

    def _credentials(self, ctx: SplitContext, col: str, values: pd.Series) -> Issue | None:
        hits: dict[str, int] = {}
        examples: list[str] = []
        rows = pd.Series(False, index=values.index)
        for kind, (_, pattern, _) in SECRETS.items():
            matched = values.str.extract(f"({pattern.pattern})", flags=pattern.flags, expand=False).dropna()
            if matched.empty:
                continue
            hits[kind] = len(matched)
            rows.loc[matched.index] = True
            examples.extend(mask_secret(v) for v in matched.head(2))
        if not hits:
            return None
        share = rows.sum() / len(values)  # of non-empty values (possibly a sample)
        n = max(1, int(round(share * ctx.df[col].notna().sum())))
        confirmed = any(SECRETS[k][2] for k in hits)
        labels = ", ".join(f"{SECRETS[k][0]} ({hits[k]})" for k in hits)
        return self.issue(
            "secrets.credentials", f"Column '{col}' contains credentials",
            severity=Severity.CRITICAL, category=Category.SECURITY,
            confidence=Confidence.CONFIRMED if confirmed else Confidence.SUSPECTED,
            description=(
                f"{plural(n, 'value')} in '{col}' ({pct(share)} of non-empty values) contain {labels} "
                f"(e.g. {', '.join(dict.fromkeys(examples[:3]))}; masked)."
            ),
            why=WHY,
            suggestion=(
                "Revoke and rotate every exposed credential first: removing it from the data does not "
                f"undo the exposure. Then drop '{col}' or replace the secrets with a placeholder, and "
                "check where else the data was copied."
            ),
            fix_code=(
                f"from datasentry.detectors.secrets import mask_secrets\n"
                f"df[{col!r}] = df[{col!r}].map(lambda v: mask_secrets(v) if isinstance(v, str) else v)"
            ),
            columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            examples=list(dict.fromkeys(examples))[:5], details={"kind": "secret", "kinds": hits},
        )

    def _confidential(self, ctx: SplitContext, col: str, values: pd.Series) -> Issue | None:
        if values.str.len().mean() < 20:  # markers matter in free text, not in short labels
            return None
        marked = values[values.str.contains(CONFIDENTIAL, na=False)]
        if len(marked) < 3:
            return None
        share = len(marked) / len(values)  # of non-empty values (possibly a sample)
        n = max(1, int(round(share * ctx.df[col].notna().sum())))
        terms = marked.str.extract(f"({CONFIDENTIAL.pattern})", flags=CONFIDENTIAL.flags, expand=False).str.lower().value_counts()
        return self.issue(
            "secrets.confidential_text", f"{plural(n, 'text')} in '{col}' marked as confidential",
            severity=Severity.WARNING, category=Category.SECURITY, confidence=Confidence.SUSPECTED,
            description=(
                f"{pct(share)} of non-empty values in '{col}' contain confidentiality markers such as "
                f"{', '.join(repr(t) for t in terms.index[:3])}."
            ),
            why=(
                "Documents marked confidential are usually not cleared for training or sharing. "
                "Using them can breach agreements with customers or partners."
            ),
            suggestion=(
                "Check with the data owner whether these texts may be used. Remove them if not, "
                "and record the decision with the dataset."
            ),
            columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            details={"markers": terms.head(5).to_dict()},
        )
