<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/logo.svg" alt="DataSentry" width="360">
</p>

<p align="center">
  <b>Find quality problems, leakage and drift in ML datasets, before they reach your model.</b>
</p>

<p align="center">
  <a href="https://github.com/Priyansu0/datasentry/actions/workflows/ci.yml"><img src="https://github.com/Priyansu0/datasentry/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Priyansu0/datasentry/actions/workflows/ci.yml"><img src="https://github.com/Priyansu0/datasentry/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <a href="https://github.com/Priyansu0/datasentry/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

```bash
pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"
datasentry inspect ./my-dataset
```

DataSentry reads your dataset, profiles every column, runs more than 60 checks, and writes an HTML report. Each finding comes with an explanation and a suggested fix. **It runs entirely on your machine.** Nothing is uploaded anywhere.

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/terminal.svg" alt="datasentry inspect output in a terminal" width="820">
</p>

## Why

Most model bugs are data bugs. A test set that overlaps the training set, a column that encodes the label, or `-999` used as "unknown" will each give you a model that scores well in evaluation and fails in production. DataSentry finds these problems automatically and tells you how sure it is about each one:

- **confirmed** findings are facts about the data (87 test rows also appear in train).
- **suspected** findings are patterns that need a human to judge (this feature predicts the label almost perfectly; is it available at prediction time?).

## What it checks

| Area | Examples |
|---|---|
| **Completeness** | missing values, empty columns, unlabeled rows, placeholders like `"N/A"`, `"?"`, `-999`, mostly empty rows |
| **Uniqueness** | duplicate rows, rows duplicated apart from an ID, copied columns, duplicate images |
| **Validity** | mixed types, numbers or dates stored as text, constant columns, extreme values, `inf`, corrupt or tiny images, exported index columns |
| **Consistency** | `"Paris"` vs `"paris "`, identical rows with conflicting labels, schema or type differences between splits, unseen categories, mixed image colour modes |
| **Balance** | class imbalance, rare classes, label shift between splits, classes missing from a split |
| **Leakage** | train/test overlap (exact and perceptual for images), same customer or patient in several splits, features that predict the target almost perfectly, target-named columns, data sorted by label, test period overlapping training |

Run `datasentry detectors` to list every check. See [docs/detectors.md](https://github.com/Priyansu0/datasentry/blob/main/docs/detectors.md) for the full catalogue with issue codes.

## Supported data

| Kind | Formats |
|---|---|
| Tabular | CSV, TSV, Excel (`.xlsx`, `.xls`), Parquet, Feather, JSON, JSON Lines |
| Splits | a folder with `train.csv` / `valid.csv` / `test.csv` (any supported format), `train/` `test/` sub-folders, or Excel sheets named `train` / `test` |
| Images | folders laid out as `class/img.jpg` or `split/class/img.jpg` (JPEG, PNG, BMP, GIF, WebP, TIFF) |
| In memory | pandas or polars DataFrames, dicts of DataFrames, PyTorch / NumPy map-style datasets |

## The report

Every inspection writes a single HTML file containing:
- a quality score with a transparent breakdown;
- each issue, with why it matters and a code snippet to fix it;
- column statistics, distributions, missing values and correlations;
- for images, class balance and image dimensions.

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/report.png" alt="HTML report: score, summary and issues" width="820">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/report-charts.png" alt="HTML report: charts" width="820">
</p>

## Quick start

### Command line

```bash
datasentry inspect data.csv                       # summary + datasentry-report.html
datasentry inspect ./data --target label --open   # folder of splits, open the report
datasentry inspect ./images                       # image classification folders
datasentry compare v1.parquet v2.parquet          # what changed between versions?
datasentry check ./data --min-score 80            # quality gate: exit 1 on failure
datasentry report data.csv -f json -o report.json # machine-readable report
datasentry dashboard                              # local web UI
```

### Python

```python
import datasentry

report = datasentry.inspect("./data", target="label")

print(report.score, report.grade)          # 72.4 C
for issue in report.critical:
    print(issue.title, "→", issue.suggestion)

report.to_html("report.html")
report.to_json("report.json")

# In a training script: stop early if the data is bad
report.check(min_score=80, fail_on=["critical"])     # raises QualityGateError

# pandas
df.datasentry.inspect(target="churned")

# Compare versions
diff = datasentry.compare("customers_v1.csv", "customers_v2.csv")
print(diff.drifted_columns, diff.new_issues)
```

### PyTorch

```python
from datasentry.integrations.pytorch import check_before_training

check_before_training(train_dataset, min_score=80, max_samples=5_000)
```

This checks for samples that fail to load, NaN/Inf values, inconsistent shapes, dtypes and value scales, duplicates, and label balance. Read more in [docs/pytorch.md](https://github.com/Priyansu0/datasentry/blob/main/docs/pytorch.md).

## Compare dataset versions

`datasentry compare old new` reports removed and added columns, type changes, distribution drift per column (PSI and Kolmogorov–Smirnov), new categories, label shift, and which quality issues are new or resolved. For image folders it also reports images added, removed or moved to another class.

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/compare.png" alt="Comparison report" width="820">
</p>

## Quality gates in CI

```yaml
# .github/workflows/data.yml
- uses: Priyansu0/datasentry@v1
  with:
    path: data/
    target: label
    min-score: 80
    fail-on: critical
```

The action writes a summary to the job page and uploads the HTML report as an artifact. See [docs/github-actions.md](https://github.com/Priyansu0/datasentry/blob/main/docs/github-actions.md). Exit codes for `datasentry check`: `0` passed, `1` failed the gate, `2` error.

## Dashboard

```bash
pip install "datasentry[dashboard] @ git+https://github.com/Priyansu0/datasentry"
datasentry dashboard ./data
```

A local web UI to run inspections and comparisons, browse history, and open full reports. It binds to `127.0.0.1` by default.

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/dashboard.png" alt="Dashboard" width="820">
</p>

## Configuration

`datasentry init` writes a commented `datasentry.toml`. You can also use `[tool.datasentry]` in `pyproject.toml`:

```toml
target = "label"
id_columns = ["customer_id"]
ignore = ["outliers.*", "missing.high:notes"]   # silence findings you have reviewed

[thresholds]
missing_warning = 0.05
imbalance_critical = 20

[gate]
min_score = 80
fail_on = ["critical"]
```

## How the score works

The score starts at 100. Each issue subtracts 20 (critical), 6 (warning) or 1 (info, capped at 5 in total). Suspected findings count 0.6×, and the penalty scales with the share of affected rows. Every report lists the exact penalty of each issue, so the number is never a black box. See [docs/scoring.md](https://github.com/Priyansu0/datasentry/blob/main/docs/scoring.md).

## Architecture

```mermaid
flowchart LR
    A[Path / DataFrame / Dataset] --> B[Loader]
    B --> C[Profiler]
    C --> D[Detectors<br/>independent plug-ins]
    D --> E[Scoring]
    E --> F[Report model]
    F --> G[HTML]
    F --> H[JSON]
    F --> I[Markdown / terminal]
    F --> J[Quality gate]
    F --> K[Dashboard API]
```

Each detector is a small, independent class. Adding a check takes about 20 lines; see [docs/writing-detectors.md](https://github.com/Priyansu0/datasentry/blob/main/docs/writing-detectors.md). Third-party packages can ship detectors through the `datasentry.detectors` entry point.

## Performance

These figures come from `benchmarks/bench_inspect.py` on an Apple-silicon laptop (Python 3.13, pandas 3.1), using 21 mixed-type columns:

| Rows | Time |
|---:|---:|
| 10,000 | 0.2 s |
| 100,000 | 1.5 s |
| 1,000,000 | 8.6 s |

Your numbers will differ. Run the benchmark on your own hardware. For very large files, `--sample N` reads only the first N rows.

## Roadmap

- [x] Tabular, image and PyTorch inspection, comparison, quality gates, dashboard (v1.0)
- [ ] Audio and time-series datasets
- [ ] Polars-native engine for out-of-core datasets
- [ ] Text-dataset checks (near-duplicate documents, language mix, PII patterns)
- [ ] Hugging Face `datasets` integration
- [ ] Richer React dashboard with saved projects

Ideas and votes are welcome in [GitHub Discussions](https://github.com/Priyansu0/datasentry/discussions).

## Contributing

Contributions are very welcome. Good first issues are labelled [`good first issue`](https://github.com/Priyansu0/datasentry/labels/good%20first%20issue). Read [CONTRIBUTING.md](https://github.com/Priyansu0/datasentry/blob/main/CONTRIBUTING.md) to set up a dev environment (about two minutes). A new detector is a great first PR.

## License

[MIT](https://github.com/Priyansu0/datasentry/blob/main/LICENSE)
