# GitHub Actions

## Using the action

```yaml
name: Data quality
on:
  pull_request:
    paths: ["data/**"]

jobs:
  datasentry:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - uses: Priyansu0/datasentry@main   # or pin a commit SHA
        id: ds
        with:
          path: data/
          target: label
          min-score: 80
          fail-on: critical          # comma-separated: critical,warning
          # confirmed-only: true     # ignore suspected findings for fail-on
          # config: datasentry.toml
      - run: echo "Score was ${{ steps.ds.outputs.score }}"
        if: always()
```

| Input | Default | Description |
|---|---|---|
| `path` | (required) | File or folder to inspect |
| `target` | inferred | Label column |
| `min-score` | none | Minimum score |
| `fail-on` | `critical` | Severities that fail the job |
| `confirmed-only` | `false` | Ignore suspected findings for `fail-on` |
| `config` | auto-discovered | Path to `datasentry.toml` |
| `report-name` | `datasentry-report` | Artifact name; empty to skip the upload |

Outputs: `score`, `passed`.

The action writes a Markdown summary to the job page and uploads the HTML and JSON reports as an artifact.

## Without the action

```yaml
- run: pip install "datasentry[parquet] @ git+https://github.com/Priyansu0/datasentry"
- run: datasentry check data/ --min-score 80 --fail-on critical --report report.html
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: datasentry-report
    path: report.html
```

## Detecting drift in pull requests

```yaml
- run: git show origin/main:data/train.csv > /tmp/train_main.csv
- run: datasentry compare /tmp/train_main.csv data/train.csv --fail-on-drift
```
