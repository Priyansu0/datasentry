# Tutorial 2: Cleaning a messy table

**Goal:** use DataSentry's findings to fix a dataset, then prove the fix with `compare`.

```python
import numpy as np
import pandas as pd
import datasentry

df = pd.read_csv("examples/data/customers.csv")
report = datasentry.inspect(df, target="churned", id_columns=["customer_id"])
for i in report.issues:
    print(f"{i.severity.value:8} {i.code:32} {i.title}")
```

Typical output:

```
warning  imbalance.ratio                  Classes are imbalanced 5:1
warning  missing.high                     Column 'income' is 15% missing
warning  missing.disguised                Column 'referral' hides missing values as text
warning  types.inconsistent_categories    Column 'country' spells the same category in different ways
warning  duplicates.rows                  80 duplicate rows
warning  types.constant                   Column 'region_code' has a single value
warning  missing.sentinel                 Column 'age' may use -999 as a missing-value code
info     correlation.redundant            'monthly_spend' and 'spend_eur_cents' are almost perfectly correlated
info     outliers.extreme                 5 extreme values in 'monthly_spend'
...
```

Each issue carries a `fix_code` you can adapt:

```python
for i in report.issues:
    if i.fix_code:
        print(f"# {i.title}\n{i.fix_code}\n")
```

## Apply the fixes

```python
clean = (
    df.drop_duplicates()
      .drop(columns=["region_code", "spend_eur_cents"])
      .assign(
          country=lambda d: d["country"].str.strip().str.title(),
          age=lambda d: d["age"].replace(-999, np.nan),
          referral=lambda d: d["referral"].replace({"unknown": np.nan}),
          income_missing=lambda d: d["income"].isna(),
      )
)
clean["income"] = clean["income"].fillna(clean["income"].median())
clean.loc[clean["monthly_spend"] > 5_000, "monthly_spend"] = np.nan   # data-entry typos
```

## Verify

```python
after = datasentry.inspect(clean, target="churned")
print(report.score, "→", after.score)

diff = datasentry.compare(df, clean, target="churned")
print([i.title for i in diff.resolved_issues])
```

The class imbalance remains, and that's correct: it is a property of the problem, not a data error. Handle it in modelling (stratified splits, class weights, PR-AUC). Once you have reviewed it, silence it:

```toml
# datasentry.toml
ignore = ["imbalance.ratio"]
```

Next: [Tutorial 3: Catching leakage](03-leakage.md).
