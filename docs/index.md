# DataSentry

DataSentry finds, explains and fixes problems in machine-learning data before you train on it:
- missing and disguised values, duplicates and invalid types;
- outliers and class imbalance;
- train/test leakage;
- mislabelled rows;
- personal data;
- broken text and chat fine-tuning files;
- drift away from a known-good baseline;
- corrupt or duplicated images.

**[Try it in your browser →](https://priyansu0.github.io/datasentry/app/)** Drop in a CSV or Excel file and see the results in seconds. Nothing to install, and your file never leaves your computer.

Or install it:

```bash
pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"
datasentry demo                  # see it on sample data
datasentry inspect ./my-dataset  # then on yours
datasentry fix my-data.csv       # apply the safe fixes, with a reproducible script
```

Every finding comes with an explanation and a suggested fix, and says whether it is **confirmed** (a fact) or **suspected** (a pattern to review). It all runs locally, with no uploads and no telemetry, and personal data is masked in every report.

| I want to… | Read |
|---|---|
| Try it in five minutes | [Getting started](getting-started.md) |
| Learn by example | [Tutorials](tutorials/01-first-inspection.md) |
| Clean a dataset automatically | [Fixing data](fixing.md) |
| Find personal data before sharing or training | [Personal data checks](privacy-checks.md) |
| Catch broken data in production | [Data contracts](contracts.md) |
| Check text or LLM fine-tuning data | [Text and LLM data](text-and-llm.md) |
| Read from a database, URL or Hugging Face | [Data sources](data-sources.md) |
| Use it from Python or a notebook | [Python SDK](python-sdk.md) |
| Block bad data in CI | [GitHub Actions](github-actions.md) |
| Look up an issue code | [Checks and issue codes](detectors.md) |
| Add my own check | [Writing a detector](writing-detectors.md) |
