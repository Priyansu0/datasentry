"""Quality scoring.

The score starts at 100 and every issue subtracts a penalty:

    penalty = base[severity] × confidence_factor × extent

* base: critical 20, warning 6, info 1
* confidence_factor: 1.0 for confirmed findings, 0.6 for suspected ones
* extent: 0.4 + 0.6 × min(1, affected_fraction / 0.2) when the fraction of
  affected rows is known, otherwise 1.0 — so an issue touching 20%+ of the data
  costs the full base, and a tiny one costs 40% of it.

Info issues together cost at most 5 points. Category scores apply the same
penalties to only that category's issues. Every penalty is recorded in
``report.score_breakdown`` so the number is never a black box.
"""

from __future__ import annotations

from ..models import Category, Confidence, Issue, ScoreItem, Severity

BASE_PENALTY = {Severity.CRITICAL: 20.0, Severity.WARNING: 6.0, Severity.INFO: 1.0}
SUSPECTED_FACTOR = 0.6
INFO_CAP = 5.0


def issue_penalty(issue: Issue) -> float:
    base = BASE_PENALTY[issue.severity]
    if issue.confidence == Confidence.SUSPECTED:
        base *= SUSPECTED_FACTOR
    if issue.affected_fraction is not None:
        base *= 0.4 + 0.6 * min(1.0, issue.affected_fraction / 0.2)
    return round(base, 2)


def grade(score: float) -> str:
    for threshold, letter in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if score >= threshold:
            return letter
    return "F"


def _total(issues: list[Issue]) -> float:
    info = sum(issue_penalty(i) for i in issues if i.severity == Severity.INFO)
    rest = sum(issue_penalty(i) for i in issues if i.severity != Severity.INFO)
    return rest + min(info, INFO_CAP)


def score_issues(issues: list[Issue]) -> tuple[float, str, dict[str, float], list[ScoreItem]]:
    score = round(max(0.0, 100.0 - _total(issues)), 1)
    categories = {
        cat.value: round(max(0.0, 100.0 - _total([i for i in issues if i.category == cat])), 1)
        for cat in Category
    }
    breakdown = sorted(
        (
            ScoreItem(issue_key=i.key, title=i.title, category=i.category, severity=i.severity,
                      penalty=issue_penalty(i))
            for i in issues
        ),
        key=lambda s: -s.penalty,
    )
    return score, grade(score), categories, breakdown
