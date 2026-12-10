# Data contracts

A **baseline** records what good data looks like. Checking new data against it catches the changes that silently break models in production.

## Why it matters

A model assumes tomorrow's data looks like its training data. When an upstream team renames a column, a sensor starts reporting in Fahrenheit, a new product category appears or a join starts dropping values, nothing crashes: predictions just get worse. A baseline check turns these silent failures into a red build or an alert.

## Usage

**1. Record a baseline from data you trust** (usually the training set):

```bash
datasentry baseline train.csv -o datasentry.baseline.json
```

**2. Check every new batch against it:**

```bash
datasentry check todays_batch.csv --baseline datasentry.baseline.json --fail-on critical
```

The exit code is `0` if the data passes and `1` if it fails, so this drops straight into a cron job, Airflow task or CI step.

```python
import datasentry

datasentry.create_baseline("train.csv").save("datasentry.baseline.json")

report = datasentry.inspect("todays_batch.csv", baseline="datasentry.baseline.json")
report.check(fail_on=["critical"])          # raises QualityGateError on a broken contract
```

To always check against a baseline, add it to `datasentry.toml`:

```toml
baseline = "datasentry.baseline.json"
```

## What is checked

| Code | Severity | Fails when |
|---|---|---|
| `contract.missing_column` | critical | a baseline column is missing |
| `contract.type_changed` | critical | a column changed type (number, string, boolean, datetime) |
| `contract.missing_increase` | warning | missing values rose by more than 5 points and doubled |
| `contract.out_of_range` | warning / info | numbers fall outside the baseline range plus a 10% margin |
| `contract.unseen_categories` | warning / info | categories appear that the baseline never saw |
| `contract.drift` | warning / info | the distribution moved (PSI ≥ 0.25 significant, ≥ 0.10 moderate) |
| `contract.new_column` | info | a column the baseline does not have |

All the usual checks still run as well, so a batch with a broken contract *and* duplicated rows reports both.

## What is stored

The baseline is a small, readable JSON file. For each column it holds the type, missing rate, minimum, maximum, mean, decile bin edges and shares (for drift), and category shares when there are 50 or fewer categories. It contains no rows. Category names are stored, though, so treat the file like a data dictionary. Commit it next to your training code.

## Updating a baseline

When a change is intended (a new market, a new category), create a new baseline from the new reference data and commit it. The history of the file then documents how your data contract has evolved.
