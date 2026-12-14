# Writing a detector

A detector is a class with a `name`, a `scope` and a `run()` method that returns a list of issues. Detectors are independent: they never call each other, so adding one cannot break another.

```python
import datasentry
from datasentry import Detector, register
from datasentry.models import Category, Confidence, Severity


@register
class NegativeCounts(Detector):
    name = "negative_counts"
    description = "Columns named *_count must not contain negative numbers."
    scope = "split"          # "split" (once per split), "dataset" (across splits) or "image"

    def run(self, ctx):
        issues = []
        for col in ctx.df.columns:
            if not col.endswith("_count") or ctx.kind(col) != "numeric":
                continue
            bad = int((ctx.df[col] < 0).sum())
            if bad:
                issues.append(self.issue(
                    "custom.negative_count", f"'{col}' has {bad} negative values",
                    severity=Severity.WARNING,
                    category=Category.VALIDITY,
                    confidence=Confidence.CONFIRMED,
                    description=f"{bad} rows have a negative value in '{col}'.",
                    why="Counts cannot be negative; these rows are probably corrupted.",
                    suggestion="Fix the source, or set these values to missing.",
                    fix_code=f"df.loc[df[{col!r}] < 0, {col!r}] = None",
                    columns=[col],
                    affected_rows=bad,
                    affected_fraction=bad / ctx.n,
                ))
        return issues


report = datasentry.inspect("data.csv")   # the new check runs automatically
```

## The context objects

**`SplitContext`** (scope `"split"`):

| Attribute | Description |
|---|---|
| `df` | the split's DataFrame |
| `split` | split name (`"data"` when there is only one) |
| `profile` | `SplitProfile` with per-column statistics; `ctx.col(name)` and `ctx.kind(name)` are shortcuts |
| `target` | label column or `None` |
| `id_columns` | identifier columns |
| `config` | the active `Config`; use `config.thresholds` for tunable values |
| `feature_columns()` | columns other than the target and IDs |
| `sample(n=None)` | a random sample for expensive checks |

**`DatasetContext`** (scope `"dataset"`): `dataset.splits` (dict of DataFrames), `dataset.is_split`, `profiles`, `target`, `id_columns`, `config`.

**`ImageContext`** (scope `"image"`): `dataset` (with `items`, `empty_class_dirs`, `non_image_files`) and `records`, one `ImageRecord` per file with `path`, `split`, `label`, `bytes`, `md5`, `readable`, `error`, `format`, `width`, `height`, `mode`, `dhash`, `brightness_mean` and `brightness_std`.

Override `skip_reason(ctx)` to return a string when the detector does not apply. The reason is shown in the report.

## Rules

1. Use a stable, namespaced `code` (`yourpackage.something`).
2. Be honest about `confidence`: confirmed only for facts.
3. Always fill `description`, `why` and `suggestion`.
4. Add a test proving the detector is quiet on clean data.
5. Vectorise; use `ctx.sample()` for anything heavier than linear.
6. When the examples are rows, pass their index labels as `example_rows=` instead of `examples=`. Reports then show each one as `index 600 (line 602 of test.csv)` when the data came from a file.

## Shipping a detector as a plugin

Expose detectors from your own package through an entry point. DataSentry loads them automatically:

```toml
# your package's pyproject.toml
[project.entry-points."datasentry.detectors"]
negative_counts = "my_package.checks:NegativeCounts"
```

A plugin that fails to import is skipped. A plugin that raises during `run()` is listed under *skipped checks* in the report and does not crash the inspection. Set `DATASENTRY_DEBUG=1` to get the traceback.
