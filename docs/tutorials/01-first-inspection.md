# Tutorial 1: Your first inspection

**Goal:** inspect a dataset, read the report, and understand confirmed vs suspected findings. About 5 minutes.

## 1. Get example data

```bash
pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"
git clone https://github.com/Priyansu0/datasentry && cd datasentry
python examples/generate_datasets.py
```

This creates several synthetic datasets in `examples/data/`, each with known, deliberately planted problems.

## 2. A clean dataset first

```bash
datasentry inspect examples/data/flowers.csv
```

```
100/100  grade A   ✖ 0 critical  ▲ 0 warnings  ● 0 info
Target  species (inferred)
✓ No issues found.
```

DataSentry recognised `species` as the label from its name. If it guesses wrong, pass `--target`.

## 3. A messy one

```bash
datasentry inspect examples/data/customers.csv --open
```

The browser opens `datasentry-report.html`. Look at:

1. **The score ring and category bars.** Completeness is lowest, so most problems are missing values.
2. **The issue list.** Click *Why it matters & how to fix it* on any issue for the explanation and a pandas one-liner.
3. **The tags.** `confirmed` means it is a fact (80 rows *are* duplicates). `suspected` means it is a pattern you need to judge: `-999` in `age` is *probably* a missing-value code, but only you know for sure.
4. **Columns and distributions.** The statistics and a chart for every column.
5. **How the score was computed.** The exact penalty of each issue.

## 4. The same thing from Python

```python
import datasentry

report = datasentry.inspect("examples/data/customers.csv")
print(report.score, report.grade)
for issue in report.warnings:
    print(f"- {issue.title}  [{issue.confidence.value}]")
```

Next: [Tutorial 2: Cleaning a messy table](02-messy-table.md).
