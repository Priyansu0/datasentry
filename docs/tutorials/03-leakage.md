# Tutorial 3: Catching leakage

**Goal:** find the three most common kinds of leakage in a train/test split.

```bash
datasentry inspect examples/data/loans --target defaulted
```

```
✖  Classes are imbalanced 29:1  [train]
✖  87 rows of 'test' also appear in 'train'  [test]                       confirmed
✖  Feature 'collections_status' almost perfectly predicts 'defaulted'    suspected
▲  'purpose' has categories in 'test' never seen in 'train'  [test]
▲  415 IDs in 'applicant_id' appear in both 'train' and 'test'  [test]    suspected
```

## 1. Row overlap (confirmed)

87 test rows are exact copies of training rows. The model has seen them, so test accuracy is inflated. This is a fact, and the fix is mechanical: deduplicate **before** splitting.

## 2. Target proxy (suspected)

`collections_status` alone predicts `defaulted` with ~100% balanced accuracy. DataSentry can't know whether this column exists when you make a prediction. Here it doesn't: a loan only goes to collections *after* it defaults. That's why the finding is *suspected*: a human has to decide. Drop it.

DataSentry uses **balanced accuracy** (mean per-class recall) of a one-column lookup table. With a 29:1 class ratio, plain accuracy would be 97% just by predicting "no default", and real leaks would be hidden.

## 3. Entity overlap (suspected)

The same `applicant_id` occurs in train and test. Even without identical rows, the model can learn the *applicant* rather than the pattern. Split by group:

```python
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(df, groups=df["applicant_id"]))
```

DataSentry treats columns as identifiers when they look like IDs (unique values, or names like `*_id`). You can also declare them: `id_columns = ["applicant_id"]`.

## Gate it

```bash
datasentry check examples/data/loans --target defaulted --forbid "leakage.split_overlap"
echo $?   # 1
```

Next: [Tutorial 4: A quality gate in CI](04-ci-gate.md).
