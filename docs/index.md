# DataSentry

DataSentry inspects machine-learning datasets and tells you what is wrong with them before you train: missing and disguised values, duplicates, invalid types, outliers, class imbalance, train/test leakage, drift between versions, and corrupt or mislabeled images.

```bash
pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"
datasentry inspect ./my-dataset
```

It explains every finding, says whether it is **confirmed** (a fact) or **suspected** (a pattern to review), and suggests a fix. It runs locally, with no uploads and no telemetry.

| I want to… | Read |
|---|---|
| Try it in five minutes | [Getting started](getting-started.md) |
| Learn by example | [Tutorials](tutorials/01-first-inspection.md) |
| Use it from Python or a notebook | [Python SDK](python-sdk.md) |
| Block bad data in CI | [GitHub Actions](github-actions.md) |
| Look up an issue code | [Checks and issue codes](detectors.md) |
| Add my own check | [Writing a detector](writing-detectors.md) |
