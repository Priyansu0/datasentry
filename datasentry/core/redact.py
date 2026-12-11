"""Keep personal data out of reports.

Reports are made to be shared: attached to tickets, uploaded as CI artifacts,
sent to colleagues. So after the checks run, DataSentry masks

* every value shown for a column found to hold personal data (top values and
  chart labels in the column profile), and
* anything that looks like an email address, card number, IBAN, SSN, phone
  number, IP address or credential (API key, token, private key, password) in
  issue titles, descriptions, examples and details.

Turn it off with ``Config(redact=False)`` or ``redact = false`` in
``datasentry.toml`` if the reports never leave a trusted environment.
"""

from __future__ import annotations

import re
from typing import Any

from ..detectors.privacy import (
    CARD,
    EMAIL,
    IBAN,
    IPV4,
    PHONE,
    SSN,
    iban_ok,
    luhn_ok,
    mask,
    phone_ok,
)
from ..detectors.secrets import mask_secrets
from ..models import Category, Report

_RULES = [
    ("email", EMAIL, None),
    ("iban", IBAN, iban_ok),
    ("card", CARD, luhn_ok),
    ("ssn", SSN, None),
    ("ip", IPV4, None),
    ("phone", PHONE, phone_ok),
]


def redact_text(text: str) -> str:
    """Mask anything in ``text`` that looks like personal data or a credential."""
    if text:
        text = mask_secrets(text)
    if not text or not any(ch.isdigit() or ch == "@" for ch in text):
        return text
    for kind, pattern, validator in _RULES:
        def repl(m: re.Match[str], kind: str = kind, validator: Any = validator) -> str:
            value = m.group(0)
            if "***" in value or (validator is not None and not validator(value)):
                return value
            return mask(value, kind)

        text = pattern.sub(repl, text)
    return text


def _walk(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [_walk(v) for v in value]
    if isinstance(value, dict):
        return {(redact_text(k) if isinstance(k, str) else k): _walk(v) for k, v in value.items()}
    return value


def redact_report(report: Report) -> Report:
    pii: dict[str, str] = {}
    for issue in report.issues:
        if issue.category not in (Category.PRIVACY, Category.SECURITY) or issue.code in (
            "privacy.sensitive_columns", "secrets.confidential_text",
        ):
            continue
        for col in issue.columns:
            pii[col] = issue.details.get("kind", "text") if isinstance(issue.details, dict) else "text"

    for split in report.splits:
        for col in split.column_profiles:
            kind = pii.get(col.name)
            for item in col.top_values:
                if "value" in item and item["value"] is not None:
                    item["value"] = mask(str(item["value"]), kind) if kind and kind != "text" else _walk(str(item["value"]))
            if col.histogram and col.histogram.get("labels"):
                col.histogram["labels"] = [
                    (mask(str(v), kind) if kind and kind != "text" and not str(v).startswith("Other (") else _walk(v))
                    for v in col.histogram["labels"]
                ]

    for issue in report.issues:
        issue.title = redact_text(issue.title)
        issue.description = redact_text(issue.description)
        issue.examples = _walk(issue.examples)
        issue.details = _walk(issue.details)
    return report
