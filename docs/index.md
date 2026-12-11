---
title: Data quality checks for machine learning
hide:
  - navigation
  - toc
---

<div class="ds-hero" markdown>

<span class="ds-eyebrow">Open source · MIT licensed</span>

# Find and fix dataset problems before they reach your model

<p class="ds-lead">DataSentry inspects tabular, text and image datasets for leakage, label errors, personal data, drift and more than 90 other issues. Every finding is explained and graded as confirmed or suspected, and safe fixes come with a reproducible script. It all runs on your own machine.</p>

[Check a dataset in your browser](https://priyansu0.github.io/datasentry/app/){ .md-button .md-button--primary }
[Get started](getting-started.md){ .md-button }

<p class="ds-trust">No uploads · No telemetry · Personal data masked in every report</p>

</div>

## Why it matters

Most model failures are data failures, and they fail silently. A test set that overlaps the training set inflates accuracy. A column that is only known after the outcome leaks the answer. A few hundred wrong labels cap what any model can learn. A file that quietly changed upstream breaks a model in production. DataSentry finds these problems in seconds and tells you what to do about each one.

## What it checks

<div class="grid cards" markdown>

-   :material-source-branch-remove:{ .lg .middle } **Leakage between splits**

    ---

    Rows, entities and near-copies shared between train and test, and features that give the answer away.

    [:octicons-arrow-right-24: Catching leakage](tutorials/03-leakage.md)

-   :material-tag-off-outline:{ .lg .middle } **Wrong labels**

    ---

    Rows whose label disagrees with similar rows, found with a conservative nearest-neighbour check that stays quiet on clean data.

    [:octicons-arrow-right-24: Checks and issue codes](detectors.md)

-   :material-shield-account-outline:{ .lg .middle } **Personal data**

    ---

    Emails, card numbers, IBANs, phone numbers and IP addresses, in columns and inside free text, always masked in reports.

    [:octicons-arrow-right-24: Personal data checks](privacy-checks.md)

-   :material-auto-fix:{ .lg .middle } **Safe automatic fixes**

    ---

    Duplicates, placeholders, inconsistent spellings and mistyped columns are repaired, with a pandas script of every change.

    [:octicons-arrow-right-24: Fixing data](fixing.md)

-   :material-file-certificate-outline:{ .lg .middle } **Data contracts and drift**

    ---

    Save a baseline from known-good data and fail when new data changes schema, gains categories or drifts.

    [:octicons-arrow-right-24: Data contracts](contracts.md)

-   :material-message-text-outline:{ .lg .middle } **Text and LLM data**

    ---

    Broken chat fine-tuning files, repeated or truncated text, leftover HTML, mojibake and test prompts copied into training data.

    [:octicons-arrow-right-24: Text and LLM data](text-and-llm.md)

</div>

## Use it where you work

=== "Browser"

    Open the [in-browser app](https://priyansu0.github.io/datasentry/app/), drop in a CSV, Excel, JSON or Parquet file and read the results. Nothing to install; the file never leaves your computer.

=== "Command line"

    ```bash
    pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"
    datasentry inspect data.csv        # score, findings and an HTML report
    datasentry fix data.csv            # safe fixes plus a reproducible script
    ```

=== "Python"

    ```python
    import datasentry

    report = datasentry.inspect("train.csv", target="label")
    print(report.score, report.grade)
    report.to_html("report.html")
    ```

=== "CI"

    ```yaml
    - uses: Priyansu0/datasentry@main
      with:
        path: data/
        min-score: 80
    ```

## Documentation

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
