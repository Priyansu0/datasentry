from __future__ import annotations

import pandas as pd
import pytest

import datasentry
from datasentry import GateConfig, QualityGateError
from datasentry.core.scoring import grade, issue_penalty, score_issues
from datasentry.errors import ConfigError
from datasentry.models import Category, Confidence, Issue, Severity


def _issue(sev: Severity, conf: Confidence = Confidence.CONFIRMED, frac: float | None = None,
           cat: Category = Category.VALIDITY, code: str = "x.y") -> Issue:
    return Issue(code=code, detector="t", title=code, severity=sev, confidence=conf, category=cat,
                 description="", affected_fraction=frac)


def test_penalties() -> None:
    assert issue_penalty(_issue(Severity.CRITICAL)) == 20
    assert issue_penalty(_issue(Severity.WARNING)) == 6
    assert issue_penalty(_issue(Severity.CRITICAL, Confidence.SUSPECTED)) == 12
    assert issue_penalty(_issue(Severity.CRITICAL, frac=0.0)) == 8
    assert issue_penalty(_issue(Severity.CRITICAL, frac=0.5)) == 20


def test_info_penalties_are_capped() -> None:
    score, letter, cats, breakdown = score_issues([_issue(Severity.INFO) for _ in range(30)])
    assert score == 95 and letter == "A"
    assert len(breakdown) == 30


def test_category_scores_and_floor() -> None:
    issues = [_issue(Severity.CRITICAL, cat=Category.LEAKAGE) for _ in range(6)]
    score, letter, cats, _ = score_issues(issues)
    assert score == 0 and letter == "F"
    assert cats["leakage"] == 0 and cats["completeness"] == 100


@pytest.mark.parametrize("s,g", [(95, "A"), (85, "B"), (75, "C"), (65, "D"), (10, "F")])
def test_grades(s: float, g: str) -> None:
    assert grade(s) == g


def test_gate_pass_and_fail(messy_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    good = datasentry.inspect(clean_df)
    assert good.passes(min_score=90)
    assert good.check(min_score=90) is good

    bad = datasentry.inspect(messy_df)
    result = bad.evaluate_gate(min_score=90)
    assert not result.passed and len(result.reasons) >= 2
    with pytest.raises(QualityGateError) as exc:
        bad.check(min_score=90)
    assert exc.value.result is not None and not exc.value.result.passed


def test_gate_options(messy_df: pd.DataFrame) -> None:
    r = datasentry.inspect(messy_df)
    assert not r.passes(fail_on=[], max_warnings=0)
    assert not r.passes(fail_on=[], max_missing_fraction=0.01)
    assert not r.passes(fail_on=[], forbid=["leakage.*"])
    assert r.passes(GateConfig(fail_on=[], min_score=0))
    assert r.passes({"fail_on": []})
    # Suspected-only critical issues pass when suspected findings are excluded
    only_suspected = [i for i in r.critical if i.confidence == Confidence.CONFIRMED]
    assert r.passes(fail_on=["critical"], include_suspected=False) == (not only_suspected)
    with pytest.raises(ConfigError):
        r.evaluate_gate(not_an_option=1)


def test_report_uses_configured_gate(messy_df: pd.DataFrame) -> None:
    r = datasentry.inspect(messy_df, gate={"min_score": 99, "fail_on": []})
    assert r.score < 99
    assert r.gate and r.gate["min_score"] == 99
    assert not r.passes()                      # configured gate applies by default
    assert r.passes(min_score=0)               # explicit overrides win
