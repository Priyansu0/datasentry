"""Privacy, label-error, text, chat and text-overlap detectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import codes

import datasentry
from datasentry.detectors.privacy import iban_ok, luhn_ok, mask, phone_ok


def _card(rng: np.random.Generator) -> str:
    base = "4" + "".join(map(str, rng.integers(0, 10, 14)))
    for check in range(10):
        if luhn_ok(base + str(check)):
            return base + str(check)
    raise AssertionError


# ----------------------------------------------------------------------------- privacy
def test_privacy_finds_structured_pii(rng: np.random.Generator) -> None:
    n = 200
    df = pd.DataFrame({
        "email": [f"user{i}@example.org" for i in range(n)],
        "card": [_card(rng) for _ in range(n)],
        "iban": ["DE89 3704 0044 0532 0130 00", "GB82 WEST 1234 5698 7654 32"] * (n // 2),
        "ssn": [f"{rng.integers(100, 600)}-{rng.integers(10, 99)}-{rng.integers(1000, 9999)}" for _ in range(n)],
        "phone": [f"+1 (415) 555-{rng.integers(1000, 9999)}" for _ in range(n)],
        "ip": [f"10.0.{rng.integers(0, 255)}.{rng.integers(1, 255)}" for _ in range(n)],
        "amount": rng.normal(100, 5, n),
    })
    r = datasentry.inspect(df)
    found = {i.code: i for i in r.issues if i.category.value == "privacy"}
    assert {"privacy.email", "privacy.card", "privacy.iban", "privacy.ssn", "privacy.phone",
            "privacy.ip"} <= set(found)
    assert found["privacy.card"].severity.value == "critical"
    # Raw values must never leak into the report
    text = r.to_json()
    assert "user1@example.org" not in text
    assert df["card"][0] not in text
    assert all("***" in e or "****" in e for e in found["privacy.email"].examples)


def test_privacy_in_free_text_and_names(rng: np.random.Generator) -> None:
    n = 300
    notes = [f"Customer said the delivery was fine and arrived on day {i % 7}." for i in range(n)]
    for i in range(0, n, 25):
        notes[i] = f"Please email me at someone{i}@mail.com about the refund for order {i}."
    df = pd.DataFrame({"notes": notes, "first_name": "Ann", "dateOfBirth": "1990-01-01",
                       "api_key": "abc", "x": rng.normal(size=n)})
    r = datasentry.inspect(df)
    issue = next(i for i in r.issues if i.code == "privacy.in_text")
    assert issue.confidence.value == "confirmed" and "someone0@mail.com" not in issue.description
    named = next(i for i in r.issues if i.code == "privacy.sensitive_columns")
    assert set(named.columns) >= {"first_name", "api_key"}
    assert named.severity.value == "warning"  # a credential column raises the severity


def test_privacy_quiet_on_ordinary_data(clean_df: pd.DataFrame, rng: np.random.Generator) -> None:
    df = clean_df.assign(
        when=pd.date_range("2024-01-01", periods=len(clean_df), freq="h").astype(str),
        amount=[f"{v:.2f}" for v in rng.uniform(1e6, 1e8, len(clean_df))],
        order_id=rng.integers(10**9, 10**10, len(clean_df)),
    )
    assert not [i for i in datasentry.inspect(df).issues if i.category.value == "privacy"]


@pytest.mark.parametrize(("value", "ok"), [
    ("4111 1111 1111 1111", True), ("4111 1111 1111 1112", False), ("0000000000000000", False),
])
def test_luhn(value: str, ok: bool) -> None:
    assert luhn_ok(value) is ok


def test_validators_and_mask() -> None:
    assert iban_ok("GB82 WEST 1234 5698 7654 32") and not iban_ok("GB00 WEST 1234 5698 7654 32")
    assert phone_ok("+44 20 7946 0958") and not phone_ok("2024-01-15 10:30:00") and not phone_ok("1234567890")
    assert mask("jane.doe@example.com", "email") == "j***@e***.com"
    assert mask("4111111111111111", "card") == "****1111"
    assert mask("10.1.2.3", "ip").startswith("10.")


# ----------------------------------------------------------------------------- label errors
def _blobs(rng: np.random.Generator, n: int = 900, flips: int = 18) -> tuple[pd.DataFrame, set]:
    centers = np.array([[0, 0, 0], [5, 5, 0], [0, 5, 5]])
    y = rng.integers(0, 3, n)
    x = centers[y] + rng.normal(0, 1, (n, 3))
    names = np.array(["cat", "dog", "bird"])
    labels = names[y]
    flipped = rng.choice(n, flips, replace=False)
    labels[flipped] = names[(y[flipped] + 1) % 3]
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    df["noise"] = rng.normal(0, 3, n)
    df["label"] = labels
    return df, set(flipped.tolist())


def test_label_errors_found(rng: np.random.Generator) -> None:
    df, flipped = _blobs(rng)
    r = datasentry.inspect(df, target="label")
    issue = next(i for i in r.issues if i.code == "labels.suspected_errors")
    found = {row["row"] for row in issue.details["rows"]}
    assert len(found & flipped) / len(found) >= 0.8  # precision
    assert len(found & flipped) / len(flipped) >= 0.8  # recall
    assert issue.confidence.value == "suspected"


def test_label_errors_quiet_on_clean_and_unpredictive_data(rng: np.random.Generator, clean_df: pd.DataFrame) -> None:
    df, _ = _blobs(rng, flips=0)
    assert "labels.suspected_errors" not in codes(datasentry.inspect(df, target="label"))
    # clean_df's label is random noise: features cannot judge it, so nothing is reported
    assert "labels.suspected_errors" not in codes(datasentry.inspect(clean_df, target="label"))


# ----------------------------------------------------------------------------- text
def _sentences(rng: np.random.Generator, n: int) -> list[str]:
    words = ["the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog", "while", "data", "models", "learn", "from", "reviews"]
    return [" ".join(rng.choice(words, rng.integers(8, 16))).capitalize() + f" #{i}." for i in range(n)]


def test_text_quality(rng: np.random.Generator) -> None:
    texts = _sentences(rng, 400)
    for i in range(20):
        texts[100 + i] = texts[i].upper().replace(".", "!")
        texts[200 + i] = f"<p>{texts[200 + i]}<br></p>"
    for i in range(6):
        texts[300 + i] += " CafÃ© â€™"
        texts[320 + i] = "a"
    texts[399] = "word " * 3000
    r = datasentry.inspect(pd.DataFrame({"review": texts, "stars": rng.integers(1, 6, 400)}), target="stars")
    assert {"text.duplicates", "text.html", "text.encoding", "text.too_short", "text.too_long"} <= codes(r)
    long = next(i for i in r.issues if i.code == "text.too_long")
    assert long.title == "1 text in 'review' is extremely long"


def test_text_quality_quiet_on_clean_text(rng: np.random.Generator) -> None:
    r = datasentry.inspect(pd.DataFrame({"review": _sentences(rng, 300)}))
    assert not {c for c in codes(r) if c.startswith("text.")}


def test_chat_format(tmp_path: Path) -> None:
    rows = []
    for k in range(60):
        msgs = [{"role": "user", "content": f"Question {k}?"}, {"role": "assistant", "content": f"Answer {k}."}]
        if k == 1:
            msgs = msgs[:1]
        elif k == 2:
            msgs.append({"role": "user", "content": "thanks"})
        elif k == 3:
            msgs[0]["content"] = " "
        elif k == 4:
            msgs[0]["role"] = "customer"
        elif k == 5:
            msgs.insert(1, {"role": "user", "content": "again"})
        rows.append({"messages": msgs, "source": k % 2})
    rows.append({"messages": rows[10]["messages"], "source": 1})  # same conversation, different row
    rows.append({"messages": "not a conversation", "source": 0})
    rows.append({"conversations": None, "messages": "[broken", "source": 0})
    p = tmp_path / "chat.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    r = datasentry.inspect(p)
    assert {"chat.no_assistant_reply", "chat.ends_with_user", "chat.empty_message", "chat.invalid_role",
            "chat.turn_order", "chat.duplicates"} <= codes(r)


def test_chat_sharegpt_format() -> None:
    conv = [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]
    df = pd.DataFrame({"conversations": [conv] * 3 + [[{"from": "human", "value": "only me"}]] * 20})
    assert "chat.no_assistant_reply" in codes(datasentry.inspect(df))


def test_text_overlap_between_splits(rng: np.random.Generator) -> None:
    train = pd.DataFrame({"q": _sentences(rng, 200), "y": rng.integers(0, 2, 200), "src": "a"})
    test = pd.DataFrame({"q": _sentences(rng, 60), "y": rng.integers(0, 2, 60), "src": "b"})
    test.loc[:4, "q"] = train.loc[:4, "q"].str.upper()
    r = datasentry.inspect({"train": train, "test": test}, target="y")
    issue = next(i for i in r.issues if i.code == "leakage.text_overlap")
    assert issue.affected_rows == 5 and issue.split == "test"


def test_reports_never_contain_raw_pii(tmp_path: Path) -> None:
    from datasentry.core.redact import redact_text

    emails = [f"person{i}@corp.example.com" for i in range(120)]
    df = pd.DataFrame({"email": emails * 2, "note": [f"call +44 20 7946 {1000 + i}" for i in range(240)]})
    r = datasentry.inspect(df)
    html = tmp_path / "r.html"
    r.to_html(html)
    for text in (html.read_text(), r.to_json()):
        assert "person1@corp.example.com" not in text and "7946 1001" not in text
    raw = datasentry.inspect(df, redact=False)
    assert "person1@corp.example.com" in raw.to_json()
    assert redact_text("mail a@b.com or 4111 1111 1111 1111 now") == "mail a***@b***.com or ****1111 now"
    assert redact_text("no personal data, 3.14 and 2024-01-01") == "no personal data, 3.14 and 2024-01-01"
