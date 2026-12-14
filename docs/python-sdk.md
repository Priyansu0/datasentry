# Python SDK

```python
import datasentry
```

## `datasentry.inspect(source, *, target=None, config=None, name=None, sample_rows=None, **options) -> Report`

`source` can be:

- a path to a file or folder (string or `pathlib.Path`);
- a pandas or polars DataFrame;
- a dict of split name → DataFrame, e.g. `{"train": train_df, "test": test_df}`.

`options` accepts any [configuration](configuration.md) field, e.g. `ignore=["outliers.*"]`, `id_columns=["user_id"]`, `disable=["correlation"]`.

```python
report = datasentry.inspect({"train": train, "test": test}, target="label")
```

## `Report`

| Attribute / method | Description |
|---|---|
| `score`, `grade` | 0–100 score and letter grade A–F. |
| `category_scores` | Scores for completeness, uniqueness, validity, consistency, balance, leakage. |
| `issues` | All findings, most severe first. |
| `critical`, `warnings`, `info` | Findings filtered by severity. |
| `issues_for(column=, severity=, category=, code=)` | Filter findings; `code` accepts globs. |
| `splits` | One `SplitProfile` per split, each with `column_profiles`. |
| `duplicate_rows_within_splits` | Rows repeated inside the same split (train against train, test against test). |
| `rows_shared_across_splits` | Rows of one split that are exact copies of rows in another split, or `None` when that check did not run (a single split, or the check disabled). |
| `image_profile` | Counts, classes, formats and sizes for image datasets. |
| `target`, `target_inferred` | The label column and whether it was guessed. |
| `notes`, `skipped_detectors` | What DataSentry assumed and which checks did not run. |
| `score_breakdown` | The penalty each issue contributed. |
| `to_html(path=None, offline=False)` | Write or return the HTML report. |
| `to_json(path=None)`, `to_dict()` | Machine-readable report. |
| `to_markdown()`, `summary()` | Text summaries. |
| `check(gate=None, **rules)` | Raise `QualityGateError` if the gate fails; returns the report otherwise. |
| `passes(...)`, `evaluate_gate(...)` | Same rules without raising. |

In Jupyter, a `Report` displays as a compact summary table.

## `Issue`

| Field | Example |
|---|---|
| `code` | `"leakage.split_overlap"` (stable; use it in `ignore`) |
| `title`, `description` | Human-readable summary. |
| `severity` | `info`, `warning`, `critical` |
| `confidence` | `confirmed` or `suspected` |
| `category` | `completeness`, `uniqueness`, `validity`, `consistency`, `balance`, `leakage` |
| `why_it_matters`, `suggestion`, `fix_code` | Explanation and fix. |
| `columns`, `split` | Where the issue is. |
| `affected_rows`, `affected_fraction` | How much data is affected. |
| `examples`, `details` | Sample values and raw numbers. |
| `examples_are_rows` | `True` when `examples` are row labels (the DataFrame index) rather than values. |
| `example_locations` | Where each example row is in the source file, such as `"line 602 of test.csv"` or `"row 14 of sheet 'train'"`. Empty for DataFrames and remote sources. |
| `example_labels()` | Examples as people read them: `"index 600 (line 602 of test.csv)"`. |

### Row numbers in examples

pandas numbers rows 0, 1, 2, ... in the order it reads them, so the index is not the line in the file: the header takes a line, blank lines are skipped, and a quoted value can span several lines. When DataSentry reads a CSV or Excel file itself, it re-reads the file to find the line (CSV) or sheet row (Excel) where each example row starts, and shows both. If the number of records it finds does not match what pandas loaded, it shows only the index rather than a position that might be wrong. Use the index with `df.loc[...]`, and the line or row to find the record in an editor or spreadsheet.

## Quality gates

```python
report.check(min_score=80)                                   # default fail_on=["critical"]
report.check(fail_on=["critical", "warning"], include_suspected=False)
report.check(forbid=["leakage.*"], max_missing_fraction=0.2)
report.check(datasentry.GateConfig(min_score=90, fail_on=[]))
```

## Fixing data

```python
result = datasentry.fix("data.csv", target="label")      # or a DataFrame
result.df                    # cleaned DataFrame
result.actions               # FixAction(code, title, script, columns, changed, confidence)
result.needs_review          # issues that need a decision
result.before.score, result.after.score
result.save("clean.parquet", script="clean.py")
```

See [Fixing data](fixing.md).

## Data contracts

```python
baseline = datasentry.create_baseline("train.csv", target="label")
baseline.save("datasentry.baseline.json")
baseline = datasentry.Baseline.load("datasentry.baseline.json")

report = datasentry.inspect("new.csv", baseline=baseline)   # a Baseline, dict or path
```

See [Data contracts](contracts.md).

## Comparing versions

```python
diff = datasentry.compare("v1.csv", "v2.csv", target="label")
diff.score_delta, diff.added_columns, diff.removed_columns
for d in diff.drifted_columns:
    print(d.column, d.drift, d.psi, d.ks_pvalue)
diff.new_issues, diff.resolved_issues, diff.changes
diff.to_html("diff.html")
```

## pandas accessor

```python
df.datasentry.inspect(target="label")
df.datasentry.check(min_score=80)
df.datasentry.profile()
df.datasentry.compare(other_df)
```

## Lower-level helpers

```python
datasentry.load(path)            # TabularDataset or ImageDataset
datasentry.profile(df)           # SplitProfile with column statistics
from datasentry.reports.json import load_report
report = load_report("report.json")   # back to a Report object
```

## Errors

All errors derive from `datasentry.DataSentryError`: `DatasetNotFoundError`, `UnsupportedFormatError`, `DatasetLoadError`, `ConfigError`, `QualityGateError` (has `.result`). Many carry a `.hint` with a suggested fix.
