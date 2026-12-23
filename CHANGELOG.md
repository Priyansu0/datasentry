# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Issue codes are part of the public API.

## [Unreleased]

## [1.2.0] — 2026-12-24

### Added
- **Credential detection** (`secrets.credentials`): AWS, GitHub, Slack, Stripe and Google keys, JSON web tokens and private keys are confirmed findings; `password=...` style assignments are suspected. Text marked as confidential is reported as `secrets.confidential_text`. Both use the new `security` category and are always masked in reports.
- **The web app is now a full workspace**: overview, files (multi-file drag and drop with validation, progress, cancel and retry), scan history kept on the device with a retention setting, a findings list with filters, bulk triage (open, accepted risk, resolved) and CSV export, finding detail with masked evidence and remediation, a risk assessment, report exports (HTML, JSON, CSV), and settings for theme, retention, file size and deleting all data.
- `datasentry demo` writes `app_logs.csv`, an application log export with leaked (randomly generated) credentials.
- **Website with an in-browser app** at <https://priyansu0.github.io/datasentry/app/>: drop a CSV, Excel, JSON or Parquet file and get the score, every finding with its explanation, the full HTML report, and the safe fixes with a cleaned file and script to download. It runs the real DataSentry package with Pyodide, served from the site itself rather than a third-party CDN (so it works on networks that block CDNs), so files never leave the visitor's computer. Only the core runtime (about 25 MB, cached after the first visit) loads at start-up; Parquet support and the plotting library load when first needed. While it starts, the app shows how many megabytes have arrived, so a slow connection is visibly progressing. The runtime is kept in the browser's Cache Storage per Pyodide version, so returning visitors do not download it again after the site is updated. A test file can be added to check for train/test leakage, and four sample datasets show each kind of problem.
- Examples that point at rows now say where the row is in the file: `index 600 (line 602 of test.csv)` for CSV, `row 14 of sheet 'train'` for Excel. The line is read from the file itself, so blank lines, the header and values that span several lines are counted correctly; when it cannot be determined for certain, only the index is shown. New `Issue` fields `examples_are_rows` and `example_locations`, the `example_labels()` method, and an `example_rows=` argument for detector authors.
- The documentation is now published as a website at <https://priyansu0.github.io/datasentry/>, built and deployed by the `Website` workflow on every push to `main`.

### Changed
- GitHub Actions used by the workflows and by the DataSentry action updated to their current major versions (checkout v7, setup-python v7, upload-artifact v7, download-artifact v8, cache v6, Pages actions v5).

### Fixed
- The browser app keeps the name of an uploaded file, including spaces and accented letters, so findings name the file you added (`line 602 of my data.csv`) and downloads keep their names. Only characters that could leave the file's own folder are replaced.
- Reports with several splits no longer show a single "Duplicate rows 0" next to a train/test leak. The HTML report shows "Duplicates within splits" and "Rows also in another split" side by side (highlighted when above zero, "not checked" when that check did not run), and the terminal, text and Markdown summaries say the same. New `Report.duplicate_rows_within_splits` and `Report.rows_shared_across_splits`. Thanks to an early tester for both reports.

## [1.1.0] — 2026-12-11

### Added
- **`datasentry fix`** and `datasentry.fix()`: apply safe, mechanical fixes (duplicates, placeholders, inconsistent spellings, numbers and dates stored as text, empty and constant columns, `inf`) and write a standalone pandas script that reproduces every change. Judgement calls are listed, never applied.
- **Personal data checks** (`privacy.*`): emails, Luhn-verified card numbers, checksum-verified IBANs, US SSNs, phone numbers, IP addresses, personal data inside free text, and sensitive column names.
- **Redaction**: personal data is masked in every report by default (`redact = false` to turn off).
- **Label errors** (`labels.suspected_errors`): rows whose label disagrees with their nearest neighbours, using relevance-weighted features; silent when features cannot predict the label.
- **Text checks** (`text.*`): near-duplicate texts, leftover HTML, broken encoding, near-empty and extremely long texts.
- **Chat fine-tuning checks** (`chat.*`) for the OpenAI `messages` and ShareGPT formats.
- **Text contamination** between splits (`leakage.text_overlap`).
- **Data contracts**: `datasentry baseline`, `--baseline` on `inspect`/`report`/`check`, `create_baseline()` and `contract.*` checks for missing columns, type changes, range violations, unseen categories, missing-value spikes and drift.
- **Data sources**: SQLite files and tables (`data.db::table`), SQLAlchemy database URLs, `https://` URLs, Hugging Face datasets (`hf://name`) and `DatasetDict` objects.
- **`datasentry demo`**: sample datasets with planted problems and a first report in seconds. Sample data now includes support tickets with personal data, a chat fine-tuning file and a table with flipped labels.
- "Next step" hint after `inspect` when issues can be fixed automatically.
- Documentation: fixing, personal data, data contracts, text and LLM data, data sources.

### Changed
- `types.inconsistent_categories` now maps every variant to the most common spelling instead of lower-casing.
- `missing.sentinel` records the sentinel value in `details`.
- The single-feature `purity()` helper moved to `datasentry.core.stats` so detectors stay independent.
- Benchmarks re-measured with all checks enabled.

### Fixed
- CLI crash on Windows when output goes to a pipe with a non-UTF-8 encoding.
- Install hints were missing their `[extra]` because Rich parsed it as markup.
- Singular/plural wording in several issue titles.

## [1.0.0] — 2026-12-10

### Added
- `datasentry inspect | report | compare | check | detectors | init | dashboard` commands.
- Loaders for CSV, TSV, Excel, Parquet, Feather, JSON and JSON Lines; split folders; image folders; pandas/polars DataFrames.
- Profiling: column kinds, statistics, histograms and Spearman correlations.
- Detectors: missing values (incl. disguised placeholders and numeric sentinels), duplicates (rows, ID-only differences, conflicting labels, columns), data types, outliers (log-scale aware), class imbalance, leakage (target proxies, name echoes, sorted data), dataset structure, redundant features, cross-split leakage and consistency, image integrity, duplicates (exact and perceptual), properties and labels.
- Confirmed vs suspected confidence on every finding.
- Transparent quality score with category sub-scores and per-issue penalties.
- HTML (Plotly, optional offline mode), JSON, Markdown and terminal reports.
- Dataset comparison: schema changes, PSI/KS drift, label shift, new and resolved issues, image relabeling.
- Quality gates (`report.check()`, `datasentry check`) and a GitHub Action with job summaries.
- PyTorch / NumPy dataset inspection and `check_before_training()`.
- pandas accessor `df.datasentry`.
- Local FastAPI dashboard with history and optional persistence.
- Plugin system via the `datasentry.detectors` entry point.
