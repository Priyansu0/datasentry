"""Credentials and confidential-text detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

import datasentry
from datasentry import demo
from datasentry.detectors.secrets import mask_secret, mask_secrets

AWS = "AKIA" + "Q" * 16
GITHUB = "ghp_" + "a1" * 18


def _frame(cfg_values: dict[int, str], notes: dict[int, str] | None = None, n: int = 60) -> pd.DataFrame:
    cfg = ["debug=false"] * n
    note = [f"Ticket {i}: customer asked about billing for order {1000 + i}." for i in range(n)]
    for i, v in cfg_values.items():
        cfg[i] = v
    for i, v in (notes or {}).items():
        note[i] = v
    return pd.DataFrame({"id": range(n), "cfg": cfg, "note": note})


def _security(report):
    return {i.code: i for i in report.issues if i.category.value == "security"}


def test_known_key_formats_are_confirmed_and_masked():
    report = datasentry.inspect(_frame({1: f"key {AWS} used", 2: f"token {GITHUB}"}))
    issue = _security(report)["secrets.credentials"]
    assert issue.severity.value == "critical" and issue.confidence.value == "confirmed"
    assert issue.affected_rows == 2 and issue.details["kinds"] == {"aws_key": 1, "github_token": 1}
    text = report.to_json() + report.to_html()
    assert AWS not in text and GITHUB not in text
    assert "AKIA****" in issue.description


def test_password_assignment_alone_is_suspected():
    issue = _security(datasentry.inspect(_frame({4: "password=hunter2hunter"})))["secrets.credentials"]
    assert issue.confidence.value == "suspected"
    assert "hunter2hunter" not in issue.description


def test_confidential_markers_need_several_texts():
    marked = "CONFIDENTIAL - internal use only. Pricing plan for the enterprise tier."
    assert "secrets.confidential_text" not in _security(datasentry.inspect(_frame({}, {1: marked, 2: marked})))
    issue = _security(datasentry.inspect(_frame({}, {i: marked for i in range(5)})))["secrets.confidential_text"]
    assert issue.confidence.value == "suspected" and issue.affected_rows == 5


def test_clean_data_and_lookalikes_are_quiet():
    df = _frame({1: "AKIA too short", 2: "password: no", 3: "the secret ingredient is love"})
    assert _security(datasentry.inspect(df)) == {}
    for name in ("customers", "tickets"):
        sample = demo.messy_customers(np.random.default_rng(0)) if name == "customers" else demo.support_tickets(
            np.random.default_rng(0))
        assert _security(datasentry.inspect(sample)) == {}


def test_app_logs_sample():
    report = datasentry.inspect(demo.app_logs(np.random.default_rng(42)))
    found = _security(report)
    assert found["secrets.credentials"].affected_rows == 40
    assert found["secrets.confidential_text"].affected_rows == 18


def test_masking_helpers():
    assert mask_secret(AWS) == "AKIA****"
    assert mask_secret("-----BEGIN RSA PRIVATE KEY-----") == "-----BEGIN PRIVATE KEY----- ****"
    assert mask_secrets(f"api_key = '{'x' * 20}' and {GITHUB}") == "api_key = '****' and ghp_****"
