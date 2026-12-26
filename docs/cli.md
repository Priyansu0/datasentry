# Command line

```
datasentry [--version] COMMAND [OPTIONS]
```

| Command | What it does |
|---|---|
| `demo [DIR]` | Create sample datasets with known problems and inspect one. The fastest way to see what DataSentry does. |
| `inspect PATH` | Print a summary and write an HTML report (default `datasentry-report.html`). PATH can be a file, folder, `.zip`, SQLite file, URL or `hf://` dataset; see [Data sources](data-sources.md). |
| `fix PATH` | Apply safe fixes; write `<name>.clean.<ext>` and a `<name>.clean.py` script. See [Fixing data](fixing.md). |
| `rename PATH` | Write a copy of a folder or zip with consistent, numbered file names. See [File checks](file-names-and-sizes.md). |
| `baseline PATH` | Save a data contract (`datasentry.baseline.json`) to check future data against. See [Data contracts](contracts.md). |
| `report PATH` | Write a report without the terminal summary. `-f html\|json\|markdown`. |
| `compare OLD NEW` | Compare two versions; writes `datasentry-compare.html`. |
| `check PATH` | Quality gate for CI. Exit `0` pass, `1` fail, `2` error. |
| `detectors` | List every available check, including plugins. |
| `init` | Write an example `datasentry.toml`. |
| `dashboard [PATHS…]` | Start the local web dashboard. |

## Common options

| Option | Commands | Meaning |
|---|---|---|
| `-t, --target COL` | all | Label column (otherwise inferred from its name). |
| `-c, --config FILE` | inspect, report, check, compare | Use this `datasentry.toml`. |
| `--sample N` | inspect, report, check | Read only the first N rows of each file. |
| `--ignore CODE` | inspect, report, check | Drop findings matching a code glob; repeatable. `--ignore "outliers.*"` |
| `--disable NAME` | inspect, report, check | Skip a detector; repeatable. |
| `-o, --output FILE` | inspect, report, compare | Report path. |
| `--json FILE` | inspect, compare, check | Also write a JSON report. |
| `-f, --format` | inspect, compare, check | Terminal output: `text`, `json`, `markdown`, `none`. |
| `--offline` | inspect, report, compare | Embed plotly.js so the HTML works without internet (≈4 MB larger). |
| `--open` | inspect, report | Open the HTML report in a browser. |
| `--no-report` | inspect, compare | Don't write HTML. |
| `-b, --baseline FILE` | inspect, report, check | Also check the data against a baseline. |

## `fix` options

| Option | Meaning |
|---|---|
| `-o, --output FILE` | Cleaned data; the extension picks the format (`.csv`, `.parquet`, `.xlsx`, `.json`, ...). |
| `-s, --script FILE` | Where to write the reproducible pandas script. |
| `--include-suspected` | Also apply fixes for suspected issues (numeric placeholders like `-999`). |
| `--dry-run` | Show what would change; write nothing. |

## `check` options

| Option | Meaning |
|---|---|
| `--min-score N` | Fail if the score is below N. |
| `--fail-on SEVERITY` | Fail if any issue of this severity exists (repeatable). Default from config: `critical`. |
| `--confirmed-only` | Ignore suspected findings for `--fail-on`. |
| `--max-warnings N` | Fail if there are more than N warnings. |
| `--forbid CODE` | Fail if any issue matches this code glob (repeatable), e.g. `--forbid "leakage.*"`. |
| `--report FILE` | Also write the HTML report. |

## `compare` options

`--fail-on-drift` exits with code 1 if any column drifted significantly (PSI ≥ 0.25).

## Environment variables

| Variable | Effect |
|---|---|
| `GITHUB_STEP_SUMMARY` | When set (as in GitHub Actions), a Markdown summary is appended to it. |
| `DATASENTRY_DEBUG=1` | Show full tracebacks, and let detector errors propagate instead of being reported as skipped. |
| `DATASENTRY_CACHE_DIR` | Dashboard: persist runs as JSON in this folder. |
