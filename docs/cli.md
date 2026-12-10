# Command line

```
datasentry [--version] COMMAND [OPTIONS]
```

| Command | What it does |
|---|---|
| `inspect PATH` | Print a summary and write an HTML report (default `datasentry-report.html`). |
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
