# Architecture

```mermaid
flowchart LR
    S[source: path, DataFrame, dict, Dataset] --> L[io.loader]
    L -->|TabularDataset| P[core.profiler]
    L -->|ImageDataset| IS[core.images scan]
    P --> D1[split detectors]
    P --> D2[dataset detectors]
    IS --> D3[image detectors]
    D1 & D2 & D3 --> SC[core.scoring]
    SC --> R[models.Report]
    R --> H[reports.html]
    R --> J[reports.json]
    R --> M[reports.markdown / text]
    R --> G[core.gate]
    R --> API[dashboard.app]
```

```
datasentry/
├── __init__.py          public API: inspect, compare, load, profile, Report, ...
├── config.py            Pydantic config, TOML discovery
├── models.py            Issue, Report, ComparisonReport, profiles (all Pydantic)
├── comparison.py        dataset version comparison
├── io/loader.py         files, folders, splits, images, DataFrames
├── core/
│   ├── inspector.py     the pipeline
│   ├── profiler.py      column kinds and statistics
│   ├── images.py        parallel image scanning, perceptual hashes
│   ├── stats.py         PSI, KS, row hashing (NumPy only)
│   ├── scoring.py       transparent score
│   └── gate.py          quality gates
├── detectors/           one module per concern, registered with @register
├── reports/             HTML (Jinja2 + Plotly), JSON, Markdown, text, charts
├── integrations/        pandas accessor, PyTorch
├── cli/                 Typer app + Rich rendering
└── dashboard/           FastAPI app + static single-page UI
```

## Design decisions

- **The engine comes first.** Every interface (CLI, SDK, dashboard, GitHub Action) is a thin layer over `inspect()` and the `Report` model.
- **Independent detectors.** Each detector receives a read-only context and returns issues. If one throws, it is reported as skipped and the inspection continues.
- **Confirmed vs suspected.** Findings that are facts are kept apart from patterns that need judgement, both in the scoring and in gates (`include_suspected`).
- **Local by default.** No network access during inspection, and no telemetry. HTML reports can embed their JavaScript (`--offline`).
- **Few heavy dependencies.** No SciPy or scikit-learn: drift statistics, hashing and correlation use NumPy and pandas. PyTorch is optional and duck-typed.
- **Stable contracts.** Issue codes and the JSON schema (`schema_version`) are versioned public API.
