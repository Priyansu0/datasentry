# Examples

Create the sample datasets first. They are written to `examples/data/`:

```bash
python examples/generate_datasets.py
```

| Script | What it shows |
|---|---|
| `generate_datasets.py` | Builds the sample data: a clean table, a messy table and a newer version of it, a train/test split with leakage, an imbalanced fraud table and a small image dataset with planted problems |
| `quickstart.py` | Inspect a file, read the score and issues, export HTML and JSON |
| `quality_gate.py` | Fail a pipeline when the data does not meet a minimum standard |
| `compare_versions.py` | Drift, schema changes and new or fixed issues between two versions |
| `custom_detector.py` | Write and register your own check |
| `pytorch_example.py` | Check a PyTorch-style dataset before training (runs without torch) |

From the command line:

```bash
datasentry inspect examples/data/loans
datasentry inspect examples/data/shapes
datasentry compare examples/data/customers.csv examples/data/customers_v2.csv
datasentry dashboard
```

The step-by-step tutorials are in [`docs/tutorials`](../docs/tutorials/01-first-inspection.md).
