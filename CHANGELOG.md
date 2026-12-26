# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Issue codes are part of the public API.

## [Unreleased]

### Added
- **Settings read from file names**: names such as `F59.5 2Tx (3).bin` are read as settings and repeat numbers. New findings: settings combinations with no files (`files.missing_combinations`), settings with fewer or more repeat recordings than the rest (`files.uneven_repeats`) and name parts spelled differently, such as `1tx` among `1Tx` (`files.inconsistent_spelling`).
- **Content checks for any binary file**, including raw captures without a header: byte-identical files (`files.duplicate_content`, critical when the names say different settings), files of one repeated byte (`files.blank_content`), files ending in zero padding (`files.zero_padded`), files that differ sharply from their own repeats or their folder, such as a saturated receiver (`files.content_outliers`), and settings whose recordings all differ in the same way (`files.distinct_settings`, information).
- Names that differ only in capital letters (`files.case_clash`) and names with commas, semicolons or quotes (`files.awkward_names`).

### Changed
- Zips without tables or images are read in place instead of being unpacked: a 905 MB archive of captures is checked in about 3 seconds with under 100 MB of memory.
- The web app accepts files up to 1 GB (was 100 MB by default) and reads them from disk as needed instead of copying them into memory.
- Planned repeat recordings (`x`, `x (2)`, `x (3)` across most settings) are no longer reported as leftover copies.
- Figures and summaries in `results/`, `figures/`, `plots/` and similar folders are left out when the folder also holds other data, so a folder of captures with a plots folder is checked as captures, not as an image dataset.
- An HTML page saved under any data extension (`.bin`, `.dat`, no extension) is reported as a failed download.

## [1.3.0] — 2026-12-26

### Added
- **Zip archives**: `inspect`, `report`, `check` and `compare` read a `.zip` of tables, splits, images or any other files directly, from disk or a URL. Archives with unsafe paths, a password or an implausible compression ratio are refused. The web app accepts zips too.
- **Folders of any files**: a folder or zip of `.bin` captures, `.npy` arrays, `.wav` clips and so on gets a files report (`report.kind == "files"`, `report.files_profile`) instead of "no supported data files". When the tables in a folder are only settings for other files (`capture_1.json` next to `capture_1.bin`), the files are checked.
- **File checks** (`files.*`) for zips and folders with several files: files not the exact size of the others in a fixed-size folder, empty files, content that does not match the extension (an HTML error page saved as `.npy`, binary data in a `.csv`), missing partner files (`12.bin` without `12.json`, images without labels), unusual file sizes, gaps and repeats in numbered files, numbers without leading zeros, files named unlike the rest, stray file types, leftover copies such as `photo (1).jpg`, and files that cannot be read. Set `file_size_ratio` under `[thresholds]` to require (almost) equal file sizes.
- **`datasentry rename`** and `datasentry.rename()`: write a copy of a dataset with consistent, numbered file names, keeping images matched with their labels and masks, plus a CSV of old and new names. The original is never changed.

### Changed
- More than 20 tables with the same columns in one folder are read as parts of one table instead of being reported one by one.
- Tables in ordinary sub-folders are now found.
- Reports show what a finding's share is of: rows, images or files (it said "of rows" for all of them).
- One unreadable table in a folder of unrelated tables is reported as `files.unreadable` instead of stopping the inspection. Unreadable train/validation/test files still stop it.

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
