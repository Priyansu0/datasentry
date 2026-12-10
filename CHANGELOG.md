# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Issue codes are part of the public API.

## [Unreleased]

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
