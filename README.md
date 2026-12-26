<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/logo.svg" alt="DataSentry" width="360">
</p>

<p align="center">
  <b>Data quality checks for machine learning.</b><br>
  Find, explain and fix dataset problems before they reach your model, entirely on your own machine.<br>
  <sub>Leakage · wrong labels · personal data · leaked credentials · drift · broken values · LLM fine-tuning files</sub>
</p>

<p align="center">
  <a href="https://github.com/Priyansu0/datasentry/actions/workflows/ci.yml"><img src="https://github.com/Priyansu0/datasentry/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <a href="https://github.com/Priyansu0/datasentry/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/runs-100%25%20locally-success" alt="Runs locally">
</p>

<p align="center">
  <a href="https://priyansu0.github.io/datasentry/app/"><b>▶ Try it in your browser</b></a> · nothing to install, your file never leaves your computer<br>
  <a href="https://priyansu0.github.io/datasentry/">Documentation</a>
</p>

```bash
pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"
datasentry demo                      # see it work on sample data in 10 seconds
datasentry inspect your-data.csv     # then point it at your own
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/terminal.svg" alt="datasentry inspect output in a terminal" width="820">
</p>

## Why this matters

Most model failures are data failures, and they are silent. Nothing crashes when:

- the test set shares rows with the training set, so your accuracy is inflated;
- a column like `collections_status` quietly encodes the label you are predicting;
- `-999` means "unknown", but the model treats it as a real age;
- 2% of your labels are simply wrong;
- customer emails and phone numbers end up in a training set, or in a model's answers;
- next month's data arrives with a renamed column, a new category or prices in cents instead of euros.

Each of these gives you a model that looks good in evaluation and fails in production. DataSentry checks for all of them in one command, explains every finding in plain language, and says how sure it is:

- **confirmed** findings are facts about the data ("87 test rows also appear in train");
- **suspected** findings are patterns that need a human decision ("this column predicts the label almost perfectly; is it available at prediction time?").

**Your data never leaves your machine.** There is no account, no upload and no telemetry, and personal data and credentials are masked in every report so reports are safe to share.

## Use it in your browser

**[Open the app](https://priyansu0.github.io/datasentry/app/)**: no installation and no account. Drop in a CSV, TSV, Excel (.xlsx), JSON, JSON Lines or Parquet file, or a zip of files (up to 1 GB each) and you get the same checks as the command line:

- **Overview and risk**: a quality score and a risk level for every scan, with the reason for it.
- **Findings**: every issue with its explanation, masked evidence and a suggested fix. Filter them, mark each one open, accepted risk or resolved, and export the list as CSV.
- **Fixes**: apply the safe fixes and download the cleaned file together with the pandas script that reproduces them.
- **Reports**: open the full HTML report, or export it as HTML, JSON or CSV.
- **Train/test checks**: add two files together to check one against the other for leakage.
- **Sample datasets**: five generated datasets, each showing a different kind of problem, clearly marked as samples.

**How it stays private:** the app runs the real DataSentry package inside your browser with [Pyodide](https://pyodide.org) (Python compiled to WebAssembly). Your files are read in the browser tab and never uploaded. Scan history is stored only in your browser, you choose how long it is kept (this session only, 7 or 30 days, or until you delete it), and one button deletes all of it.

**First visit:** the browser downloads the analysis engine once (about 24 MB, served from this project's own site rather than a third-party CDN) and keeps it for later visits, which start in a few seconds. A counter shows the download progress. Parquet support and the charts in full reports load only when you first need them. Tested in Chromium-based browsers and Safari.

For folders of splits, images, databases, contracts and CI, use the command-line tool below.

## What you can do with it

### 1. Inspect any dataset

```bash
datasentry inspect data.csv                      # a table
datasentry inspect ./data --target label         # train/valid/test splits
datasentry inspect ./images                      # image classification folders
datasentry inspect data.zip                      # a zip with many files
datasentry inspect chat.jsonl                    # LLM fine-tuning conversations
datasentry inspect "shop.db::orders"             # a SQLite table
datasentry inspect https://example.com/data.csv  # a file on the web
datasentry inspect hf://imdb                     # a Hugging Face dataset
```

You get a terminal summary and a self-contained HTML report with a quality score, every issue with its explanation and fix, column statistics and charts.

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/report.png" alt="HTML report: score, summary and issues" width="820">
</p>

### 2. Fix it automatically, and see exactly what changed

```bash
datasentry fix customers.csv
```

```
Applied 5 safe fixes
  ✓ Drop constant column 'region_code'
  ✓ Turn placeholders 'unknown' in 'referral' into missing values
  ✓ Unify 2 spellings in 'country'
  ✓ Convert 'signup_date' to dates
  ✓ Remove 80 exact duplicate rows

Needs your decision (4)
▲ Column 'age' may use -999 as a missing-value code (re-run with --include-suspected to apply)
...
Score 61 → 79 (+18)

Cleaned data: customers.clean.csv
Script:       customers.clean.py  (review it, commit it, re-run it on new data)
```

**Why it matters:** cleaning by hand is slow and undocumented. `fix` only makes mechanical, safe changes, never touches labels or anything that needs judgement, and writes a plain pandas script that reproduces every step, so the cleaning is reviewable and repeatable.

### Check and rename large sets of files

```bash
datasentry inspect captures.zip          # sizes, names, contents, missing settings and repeats
datasentry rename photos.zip --dry-run   # preview consistent names
datasentry rename photos.zip             # write a renamed copy; the original is not changed
```

```
✖  2 files identical to another file            F50 2Tx (3).bin = F80 2Tx.bin
✖  1 file with no data in it                    F100 1Tx (2).bin: every byte is 0x00
✖  2 files not the size of the others           N62 1Tx.bin: 1,500,000 bytes (others: 2,097,152 bytes, 71.5% of that)
▲  1 combination of name parts without files    F64.45 2Tx: no files (the others have 3 recordings each)
▲  1 setting with a different number of recordings  N64 2Tx: 2 of 3 recordings (no 'N64 2Tx (2)')
▲  6 files with a name part spelled differently '1tx' in 3 files, e.g. F10 1tx.bin (written '1Tx' in 42 other names)
▲  1 file whose content differs from the rest   N69.5 1Tx (3).bin: … 36.9% of values at the 16-bit limit, which suggests saturation
```

**Why it matters:** a cut-off recording, a recording saved under the wrong setting, a setting that was never recorded or an error page saved as data causes no error until training fails or quietly learns from the wrong data. DataSentry reads how your file names are built (settings × repeats) and compares each file with its own repeats and the rest of the folder, so it needs no training and no knowledge of your format. Works for any file type: radar or sensor captures, arrays, audio, images and tables. Zips are read in place, so a 1 GB archive is checked in seconds without being unpacked. See [File checks](https://priyansu0.github.io/datasentry/file-names-and-sizes/).

### 3. Protect personal data and secrets

DataSentry finds email addresses, payment card numbers (Luhn-checked), IBANs (checksum-validated), US Social Security numbers, phone numbers and IP addresses, both in dedicated columns and buried in free text, and flags columns whose names suggest sensitive data (`date_of_birth`, `passport`, `api_key`, ...).

It also finds **leaked credentials**: AWS, GitHub, Slack, Stripe and Google keys, JSON web tokens and private keys are confirmed findings, and `password=...` style assignments are suspected. Text marked as confidential is flagged for review. Values quoted in these findings are always masked (`AKIA****`), and with the default settings credentials are masked everywhere else in the report too.

**Why it matters:** models memorise their training data, and sharing personal data can break GDPR, CCPA or HIPAA. A key left in a log export that becomes training data, or is shared with a report, can be read by anyone who gets the file. Finding these before training or sharing is far cheaper than finding them afterwards.

### 4. Find mislabelled rows

```
▲ 8 rows may be mislabelled
  Row 163 is labelled 'setosa', but 10 of its 10 nearest neighbours are 'virginica'.
```

Each row's label is compared with its nearest neighbours, with features weighted by how well they predict the label. The check stays silent when the features cannot predict the label reliably, so it does not flag noise. In tests it finds over 90% of deliberately flipped labels with over 90% precision, and reports nothing on clean data.

**Why it matters:** even a few percent of wrong labels measurably lowers accuracy and makes your test score untrustworthy.

### 5. Check text and LLM fine-tuning data

For text columns: near-duplicate texts, leftover HTML, garbled encoding (`Ã©`, `â€™`), near-empty and extremely long texts. For chat files in the OpenAI `messages` or ShareGPT format: empty messages, unknown roles, conversations without an assistant reply or ending on the user, and duplicates. Across splits: **test prompts that also appear in training data** (benchmark contamination).

### 6. Guard production data with a contract

```bash
datasentry baseline train.csv                         # record what good data looks like
datasentry check todays_batch.csv --baseline datasentry.baseline.json --fail-on critical
```

The check fails when a column disappears or changes type, values fall outside the trained range, new categories appear, missing values jump, or distributions drift.

**Why it matters:** models assume tomorrow's data looks like their training data. When it doesn't, predictions degrade without any error. Run this in your pipeline, a cron job or CI, and you hear about it first.

### 7. Stop bad data in CI

```yaml
# .github/workflows/data.yml
- uses: Priyansu0/datasentry@main
  with:
    path: data/
    target: label
    min-score: 80
    fail-on: critical
```

The job fails on bad data, writes a summary to the job page and uploads the HTML report. Exit codes for `datasentry check`: `0` passed, `1` failed, `2` error.

### 8. Compare dataset versions

```bash
datasentry compare v1.parquet v2.parquet
```

Removed and added columns, type changes, per-column drift (PSI and Kolmogorov–Smirnov), new categories, label shift, and which issues are new or resolved.

## Python

```python
import datasentry

report = datasentry.inspect("data.csv", target="label")
print(report.score, report.grade)            # 72.4 C
for issue in report.critical:
    print(issue.title, "→", issue.suggestion)
report.to_html("report.html")

# In a training script: refuse to train on bad data
report.check(min_score=80, fail_on=["critical"])          # raises QualityGateError

# Clean it
result = datasentry.fix("data.csv")
result.df                                                  # the cleaned DataFrame
print(result.script(output="clean.csv"))                   # the reproducible script

# Data contracts
datasentry.create_baseline("train.csv").save("baseline.json")
datasentry.inspect("new_batch.csv", baseline="baseline.json")

# pandas, Hugging Face and PyTorch
df.datasentry.inspect(target="churned")
datasentry.inspect(load_dataset("imdb"))                   # a DatasetDict works directly
from datasentry.integrations.pytorch import check_before_training
check_before_training(train_dataset, min_score=80)
```

## Everything it checks

121 distinct issue types in these areas:

| Area | Examples |
|---|---|
| **Completeness** | missing values, empty columns, unlabelled rows, placeholders like `"N/A"` or `-999`, near-empty texts, empty or blank files, missing numbers in file sequences, recordings without their settings file, settings never recorded, missing repeat recordings |
| **Uniqueness** | duplicate rows, rows duplicated apart from an ID, copied columns, duplicate and near-duplicate texts, images and conversations, byte-identical files |
| **Validity** | mixed types, numbers or dates stored as text, constant columns, extreme values, `inf`, corrupt or tiny images, HTML and broken encoding in text, **mislabelled rows**, malformed chat conversations, files cut short or padded with zeros, files whose content does not match the extension or differs from their repeats |
| **Consistency** | `"Paris"` vs `"paris "`, conflicting labels, `1tx` vs `1Tx` in file names, schema differences between splits, unseen categories, **contract violations and drift against a baseline** |
| **Balance** | class imbalance, rare classes, label shift, classes missing from a split |
| **Leakage** | train/test overlap (exact, perceptual for images, normalised for text), shared customers or patients across splits, features that predict the target, data sorted by label, overlapping time periods |
| **Privacy** | emails, card numbers, IBANs, SSNs, phone numbers, IP addresses, personal data in free text, sensitive column names |
| **Security** | API keys and tokens (AWS, GitHub, Slack, Stripe, Google), JSON web tokens, private keys, passwords in text, text marked as confidential |

Run `datasentry detectors` for the list, or read the [full catalogue](https://priyansu0.github.io/datasentry/detectors/).

## Supported data

| Source | How |
|---|---|
| Files | CSV, TSV, Excel, Parquet, Feather, JSON, JSON Lines |
| Splits | `train.csv` / `valid.csv` / `test.csv`, `train/` `test/` folders, Excel sheets or SQLite tables named `train` / `test` |
| Images | `class/img.jpg` or `split/class/img.jpg` (JPEG, PNG, BMP, GIF, WebP, TIFF) |
| Zips and folders of files | any of the above in a `.zip`, or a folder of other files (`.bin` captures, `.npy` arrays, `.wav` clips) for the file checks |
| Databases | SQLite files (`data.db::table`); any SQLAlchemy URL (`postgresql://host/db::table`) |
| Remote | `https://` URLs (downloaded to a temporary file, then deleted); `hf://` Hugging Face datasets |
| In memory | pandas or polars DataFrames, dicts of DataFrames, Hugging Face `Dataset`/`DatasetDict`, PyTorch and NumPy datasets |

## Configuration

`datasentry init` writes a commented `datasentry.toml` (or use `[tool.datasentry]` in `pyproject.toml`):

```toml
target = "label"
id_columns = ["customer_id"]
ignore = ["outliers.*", "missing.high:notes"]   # silence findings you have reviewed
baseline = "datasentry.baseline.json"           # always check against a contract

[gate]
min_score = 80
fail_on = ["critical"]
```

## How the score works

The score starts at 100. Each issue subtracts 20 (critical), 6 (warning) or 1 (info, capped at 5 in total). Suspected findings count 0.6×, and the penalty grows with the share of affected rows. Every report lists the exact penalty of each issue, so the number is never a black box. See [scoring](https://priyansu0.github.io/datasentry/scoring/).

## Dashboard

```bash
pip install "datasentry[dashboard] @ git+https://github.com/Priyansu0/datasentry"
datasentry dashboard
```

A local web interface to run inspections and comparisons, browse history and open reports. It listens on `127.0.0.1` only.

<p align="center">
  <img src="https://raw.githubusercontent.com/Priyansu0/datasentry/main/docs/assets/dashboard.png" alt="Dashboard" width="820">
</p>

## Architecture

```mermaid
flowchart LR
    A[File / folder / URL / database / DataFrame] --> B[Loader]
    B --> C[Profiler]
    C --> D[Detectors<br/>independent plug-ins]
    X[Baseline] --> D
    D --> E[Scoring]
    E --> R[Redaction]
    R --> F[Report]
    F --> G[HTML / JSON / Markdown]
    F --> H[Quality gate]
    F --> I[Fixer + script]
    F --> J[Dashboard]
```

Each detector is a small, independent class; a broken one is reported and skipped, never crashing the run. Adding your own takes about 20 lines; see [writing detectors](https://priyansu0.github.io/datasentry/writing-detectors/).

## Performance

Measured with `benchmarks/bench_inspect.py` on an Apple-silicon laptop (Python 3.13, pandas 3.1), 21 mixed-type columns, all checks enabled:

| Rows | Time |
|---:|---:|
| 10,000 | 0.3 s |
| 100,000 | 1.7 s |
| 1,000,000 | 9.1 s |

Expensive checks (label errors, privacy) work on samples, so they stay fast on large data. Your numbers will differ; run the benchmark on your own hardware. `--sample N` reads only the first N rows of very large files.

## Documentation

[Getting started](https://priyansu0.github.io/datasentry/getting-started/) ·
[Fixing data](https://priyansu0.github.io/datasentry/fixing/) ·
[Privacy](https://priyansu0.github.io/datasentry/privacy-checks/) ·
[Data contracts](https://priyansu0.github.io/datasentry/contracts/) ·
[Text & LLM data](https://priyansu0.github.io/datasentry/text-and-llm/) ·
[Data sources](https://priyansu0.github.io/datasentry/data-sources/) ·
[CLI](https://priyansu0.github.io/datasentry/cli/) ·
[Python API](https://priyansu0.github.io/datasentry/python-sdk/) ·
[CI](https://priyansu0.github.io/datasentry/github-actions/) ·
[Tutorials](https://priyansu0.github.io/datasentry/tutorials/01-first-inspection/)

## Roadmap

- [x] Tabular, image and PyTorch inspection, comparison, quality gates, dashboard (1.0)
- [x] Automatic fixes, privacy scan, label errors, text and LLM checks, data contracts, databases, URLs and Hugging Face (1.1)
- [x] In-browser app, documentation website and credential detection (1.2)
- [ ] Publish to PyPI under a free name
- [ ] Audio and time-series datasets
- [ ] Polars-native engine for out-of-core data
- [ ] Scheduled monitoring with history in the dashboard

Ideas are welcome in [GitHub Discussions](https://github.com/Priyansu0/datasentry/discussions).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](https://github.com/Priyansu0/datasentry/blob/main/CONTRIBUTING.md) to set up a development environment in about two minutes. A new detector makes a great first pull request.

## License

[MIT](https://github.com/Priyansu0/datasentry/blob/main/LICENSE)
