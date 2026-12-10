# Tutorial 4: A quality gate in CI

**Goal:** stop bad data from being merged, and stop bad data from being trained on.

## 1. Decide the rules

Create `datasentry.toml` in your repository:

```toml
target = "label"
id_columns = ["user_id"]
ignore = ["imbalance.ratio"]          # reviewed: we handle it with class weights

[gate]
min_score = 80
fail_on = ["critical"]
include_suspected = true              # suspected leakage also blocks the merge
forbid = ["leakage.*"]
```

Try it locally:

```bash
datasentry check data/
echo $?        # 0 pass, 1 fail, 2 error
```

## 2. Add the workflow

```yaml
# .github/workflows/data-quality.yml
name: Data quality
on:
  pull_request:
    paths: ["data/**", "datasentry.toml"]
jobs:
  datasentry:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - uses: Priyansu0/datasentry@main   # or pin a commit SHA
        with:
          path: data/
```

The action reads `datasentry.toml`, writes a summary table to the pull request's checks page, and attaches the HTML report as an artifact.

## 3. Guard the training script too

```python
import datasentry

datasentry.inspect("data/").check()           # uses [gate] from datasentry.toml
# ...or for a PyTorch dataset
from datasentry.integrations.pytorch import check_before_training
check_before_training(train_ds, min_score=80)
```

A failed gate raises `datasentry.QualityGateError`. Its `.result.reasons` lists every rule that failed.
