# Comparing dataset versions

```bash
datasentry compare data/v1.parquet data/v2.parquet --target label
```

```python
diff = datasentry.compare("v1.parquet", "v2.parquet", target="label")
```

Both sides are fully inspected, then compared. Splits are combined before distributions are compared.

## What is reported

| Change | How it is measured |
|---|---|
| Removed / added columns | schema diff; removed columns are **critical** because they break pipelines |
| Type changes | inferred column kind (numeric → categorical, …) |
| Row count | flagged when it changes by 20% or more |
| Numeric drift | **PSI** over 10 quantile bins of the old data, plus the two-sample **Kolmogorov–Smirnov** statistic and p-value |
| Categorical drift | PSI over categories; new and disappeared categories listed |
| Missing values | change in missing fraction (≥ 10 points counts as drift) |
| Label distribution | class shares; new classes |
| Quality | score change; issues that are new or resolved, matched by code, split and columns |
| Images | images added and removed, and images whose class changed (matched by content hash) |

PSI levels: below 0.10 none, 0.10–0.25 moderate, 0.25 or more significant. You can change them with `drift_psi_moderate` and `drift_psi_significant`.

> With very large samples the KS p-value is tiny even for negligible shifts. Use PSI and the effect size (KS statistic) to judge importance, not the p-value alone.

## In CI

```bash
datasentry compare main_data/ pr_data/ --fail-on-drift --no-report -f markdown >> $GITHUB_STEP_SUMMARY
```
