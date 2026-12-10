"""Personal data (PII) detection.

Finds columns holding email addresses, payment card numbers, IBANs, US Social
Security numbers, phone numbers and IP addresses, personal data buried in free
text, and columns whose names suggest sensitive information.

Matched values never appear in reports: examples are always masked.
"""

from __future__ import annotations

import re

import pandas as pd

from .._utils import pct, plural
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, SplitContext, register

SAMPLE = 5000
STRUCTURED_SHARE = 0.5  # share of values that must match for a column to count as e.g. "emails"

EMAIL = re.compile(r"[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
IBAN = re.compile(r"[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}")
SSN = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)")
PHONE = re.compile(r"(?<![\w+])\+?\(?\d[\d\s().-]{6,18}\d(?!\w)")
IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")

WHY = (
    "Personal data in a training set can be memorised by the model and leaked, and "
    "sharing it may break privacy law (GDPR, CCPA, HIPAA) and your users' trust."
)

SENSITIVE_NAMES = {
    "identity": ("ssn", "social_security", "passport", "national_id", "tax_id", "taxid", "nino",
                 "driver_license", "drivers_license", "licence_number", "license_number"),
    "name": ("first_name", "firstname", "last_name", "lastname", "full_name", "fullname", "surname",
             "given_name", "family_name", "maiden_name"),
    "contact": ("email", "e_mail", "phone", "mobile", "telephone", "address", "street",
                "postcode", "postal_code", "zip", "zipcode", "ip_address", "ip_addr"),
    "birth date": ("dob", "date_of_birth", "birth_date", "birthdate", "birthday"),
    "credential": ("password", "passwd", "pwd", "secret", "api_key", "apikey", "token", "pin"),
    "special category": ("religion", "ethnicity", "ethnic", "race", "sexual_orientation",
                         "political", "health_condition", "medical_history", "disability",
                         "biometric", "genetic", "trade_union"),
}


def luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_ok(value: str) -> bool:
    v = value.replace(" ", "").upper()
    if not 15 <= len(v) <= 34:
        return False
    rearranged = v[4:] + v[:4]
    try:
        return int("".join(str(int(ch, 36)) for ch in rearranged)) % 97 == 1
    except ValueError:
        return False


_DATE_START = re.compile(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}(?!\d)")
_PLAIN_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def phone_ok(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if not 9 <= len(digits) <= 15:
        return False
    v = value.strip()
    if _DATE_START.match(v) or _PLAIN_NUMBER.fullmatch(v):  # dates, timestamps, amounts
        return False
    if IPV4.fullmatch(v):
        return False
    # A bare run of digits is more likely an ID or amount than a phone number.
    return value.strip().startswith("+") or bool(re.search(r"[\s().-]", value.strip()))


def mask(value: str, kind: str) -> str:
    v = str(value).strip()
    if kind == "email" and "@" in v:
        user, _, domain = v.partition("@")
        host, _, tld = domain.rpartition(".")
        return f"{user[:1]}***@{host[:1]}***.{tld}"
    if kind in ("card", "iban", "ssn", "phone"):
        tail = re.sub(r"\W", "", v)[-4:] if kind != "ssn" else v[-4:]
        return f"****{tail}"
    if kind == "ip":
        return v.split(".")[0] + ".***.***.***"
    return v[:1] + "***" if v else v


CHECKS = {
    # kind: (pattern, validator, label, severity, confidence)
    "email": (EMAIL, None, "email addresses", Severity.WARNING, Confidence.CONFIRMED),
    "card": (CARD, luhn_ok, "payment card numbers", Severity.CRITICAL, Confidence.CONFIRMED),
    "iban": (IBAN, iban_ok, "bank account numbers (IBAN)", Severity.CRITICAL, Confidence.CONFIRMED),
    "ssn": (SSN, None, "US Social Security numbers", Severity.CRITICAL, Confidence.SUSPECTED),
    "ip": (IPV4, None, "IP addresses", Severity.WARNING, Confidence.CONFIRMED),
    "phone": (PHONE, phone_ok, "phone numbers", Severity.WARNING, Confidence.SUSPECTED),
}
TEXT_KINDS = ("email", "card", "iban", "ssn", "phone")


def _strings(ctx: SplitContext, col: str) -> pd.Series | None:
    s = ctx.df[col]
    if pd.api.types.is_bool_dtype(s):
        return None
    if pd.api.types.is_integer_dtype(s) or (
        pd.api.types.is_float_dtype(s) and s.dropna().between(1e12, 1e19).mean() > 0.9
    ):
        # Card numbers are sometimes stored as large integers.
        v = s.dropna()
        if v.empty or not v.between(1e12, 1e19).all():
            return None
        return v.astype("int64").astype(str)
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return None
    v = s.dropna()
    if v.empty:
        return None
    return v.astype(str)


def _hash_code(col: str) -> str:
    return (
        "import hashlib\n"
        f"df[{col!r}] = df[{col!r}].map(\n"
        "    lambda v: hashlib.sha256(('your-secret-salt' + str(v)).encode()).hexdigest()[:16]\n"
        "    if pd.notna(v) else v\n"
        ")"
    )


@register
class PrivacyDetector(Detector):
    name = "privacy"
    description = "Personal data: emails, card numbers, IBANs, SSNs, phone numbers, IP addresses and sensitive columns."

    def run(self, ctx: SplitContext) -> list[Issue]:
        if ctx.n == 0:
            return []
        issues: list[Issue] = []
        flagged: set[str] = set()
        for col in map(str, ctx.df.columns):
            values = _strings(ctx, col)
            if values is None:
                continue
            sample = values.sample(SAMPLE, random_state=0) if len(values) > SAMPLE else values
            stripped = sample.str.strip()
            found = self._structured(ctx, col, values, stripped)
            if found:
                issues.append(found)
                flagged.add(col)
                continue
            if stripped.str.len().mean() >= 20:  # free text
                found = self._in_text(ctx, col, values, stripped)
                if found:
                    issues.append(found)
                    flagged.add(col)
        named = self._by_name(ctx, flagged)
        if named:
            issues.append(named)
        return issues

    def _structured(self, ctx: SplitContext, col: str, values: pd.Series, stripped: pd.Series) -> Issue | None:
        for kind, (pattern, validator, label, severity, confidence) in CHECKS.items():
            matched = stripped[stripped.str.fullmatch(pattern.pattern)]
            if validator is not None and not matched.empty:
                matched = matched[matched.map(validator)]
            share = len(matched) / len(stripped)
            if share < STRUCTURED_SHARE:
                continue
            n = int(round(share * len(values)))
            examples = [mask(v, kind) for v in matched.drop_duplicates().head(3)]
            return self.issue(
                f"privacy.{kind}", f"Column '{col}' contains {label}",
                severity=severity, category=Category.PRIVACY, confidence=confidence,
                description=(
                    f"About {pct(share)} of values in '{col}' are {label} "
                    f"(e.g. {', '.join(examples)}; masked)."
                    + (" Card numbers were checked with the Luhn checksum." if kind == "card" else "")
                    + (" IBANs were checked with the ISO 7064 checksum." if kind == "iban" else "")
                ),
                why=WHY,
                suggestion=(
                    f"Drop '{col}' if the model does not need it. If you need it to join or "
                    "deduplicate, replace it with a salted hash."
                ),
                fix_code=_hash_code(col), columns=[col], affected_rows=n,
                affected_fraction=n / ctx.n, examples=examples, details={"kind": kind},
            )
        return None

    def _in_text(self, ctx: SplitContext, col: str, values: pd.Series, stripped: pd.Series) -> Issue | None:
        hits: dict[str, int] = {}
        examples: list[str] = []
        any_hit = pd.Series(False, index=stripped.index)
        for kind in TEXT_KINDS:
            pattern, validator, *_ = CHECKS[kind]
            found = stripped.str.extract(f"({pattern.pattern})", expand=False).dropna()
            if validator is not None:
                found = found[found.map(validator)]
            if len(found):
                hits[kind] = len(found)
                any_hit.loc[found.index] = True
                examples.extend(mask(v, kind) for v in found.head(2))
        rows = int(any_hit.sum())
        if rows < 3 or rows / len(stripped) < 0.005:
            return None
        n = int(round(rows / len(stripped) * len(values)))
        kinds = ", ".join(CHECKS[k][2] for k in hits)
        severe = any(CHECKS[k][3] == Severity.CRITICAL and CHECKS[k][4] == Confidence.CONFIRMED for k in hits)
        sure = any(CHECKS[k][4] == Confidence.CONFIRMED for k in hits)
        return self.issue(
            "privacy.in_text", f"Free text in '{col}' contains personal data",
            severity=Severity.CRITICAL if severe else Severity.WARNING, category=Category.PRIVACY,
            confidence=Confidence.CONFIRMED if sure else Confidence.SUSPECTED,
            description=(
                f"{plural(n, 'value')} in '{col}' ({pct(rows / len(stripped))}) mention {kinds} "
                f"(e.g. {', '.join(examples[:3])}; masked)."
            ),
            why=WHY + " Language models are especially prone to repeating text they were trained on.",
            suggestion="Redact the personal data from the text before training or sharing.",
            fix_code=(
                f"df[{col!r}] = (df[{col!r}].astype('string')\n"
                f"    .str.replace(r{EMAIL.pattern!r}, '[EMAIL]', regex=True)\n"
                f"    .str.replace(r{PHONE.pattern!r}, '[PHONE]', regex=True))"
            ),
            columns=[col], affected_rows=n, affected_fraction=n / ctx.n,
            examples=examples[:5], details={"kinds": hits},
        )

    def _by_name(self, ctx: SplitContext, already: set[str]) -> Issue | None:
        found: dict[str, str] = {}
        for col in map(str, ctx.df.columns):
            if col in already or col == ctx.target:
                continue
            # Split camelCase, then match whole words: 'zip_code' and 'firstName' match, 'spin' does not.
            norm = re.sub(r"([a-z])([A-Z])", r"\1_\2", col)
            norm = "_" + re.sub(r"[^a-z0-9]+", "_", norm.lower()).strip("_") + "_"
            for group, names in SENSITIVE_NAMES.items():
                if any(f"_{n}_" in norm for n in names):
                    found[col] = group
                    break
        if not found:
            return None
        cols = list(found)
        listing = ", ".join(f"'{c}' ({g})" for c, g in found.items())
        credential = "credential" in found.values()
        return self.issue(
            "privacy.sensitive_columns",
            f"{plural(len(cols), 'column')} may hold personal or sensitive data",
            severity=Severity.WARNING if credential else Severity.INFO, category=Category.PRIVACY,
            confidence=Confidence.SUSPECTED,
            description=f"Judging by their names: {listing}.",
            why=WHY,
            suggestion="Check what these columns contain. Drop, generalise (e.g. birth year instead of "
            "birth date) or pseudonymise them before training or sharing.",
            fix_code=f"df = df.drop(columns={cols!r})", columns=cols,
            details={"groups": found},
        )
