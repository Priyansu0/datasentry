# Scoring

The score is a quick summary, not a verdict. Read the issues.

```
score = 100 − Σ penalty(issue)          (floored at 0)

penalty = base[severity] × confidence × extent
  base:        critical 20 · warning 6 · info 1
  confidence:  confirmed 1.0 · suspected 0.6
  extent:      0.4 + 0.6 × min(1, affected_fraction / 0.2)   (1.0 when the fraction is unknown)
```

Info-level penalties together are capped at 5 points, so many minor notes cannot sink a good dataset.

| Grade | Score |
|---|---|
| A | ≥ 90 |
| B | 80–89 |
| C | 70–79 |
| D | 60–69 |
| F | < 60 |

**Category scores** apply the same formula to one category's issues only. They show *where* the problems are: completeness, uniqueness, validity, consistency, balance and leakage.

Every report includes `score_breakdown`, the exact penalty of each issue. The HTML report shows it under *How the score was computed*.

## Why this design

- A confirmed critical problem costs 8 points when it touches a handful of rows and 20 points once it affects 20% or more. Because the score alone can hide a small but serious problem, quality gates fail on any critical issue by default (`fail_on = ["critical"]`), whatever the score.
- Suspected findings count less because they may be false alarms.
- Scaling by affected rows separates "3 rows are duplicated" from "30% are".
