# Configuration

Configuration is read, highest priority first, from:

1. arguments to `inspect()` or CLI flags;
2. a file passed with `--config` / `config=`;
3. `datasentry.toml` (or `.datasentry.toml`) in the dataset's folder or the current directory;
4. `[tool.datasentry]` in `pyproject.toml` in the current directory.

Run `datasentry init` to create a commented example.

```toml
target = "label"
ignore_columns = ["free_text_notes"]     # excluded from every check
id_columns = ["customer_id"]             # used for entity-leakage checks
disable = ["correlation"]                # detector names (see `datasentry detectors`)
ignore = ["outliers.*", "missing.high:middle_name"]
sample_rows = 500000
redact = true                            # mask personal data in reports (default)
baseline = "datasentry.baseline.json"    # also check against a data contract

[thresholds]
missing_warning = 0.05       # fraction missing that is a warning
missing_critical = 0.40      # ... that is critical
duplicate_critical = 0.10
outlier_iqr_k = 3.0          # fences at Q1 − k·IQR and Q3 + k·IQR
outlier_warning = 0.01       # outlier fraction that becomes a warning
imbalance_warning = 3.0      # majority / minority ratio
imbalance_critical = 20.0
min_class_samples = 10
leakage_purity = 0.98        # balanced accuracy of a single feature that suggests leakage
correlation = 0.98           # |Spearman| that marks two features as redundant
near_constant = 0.99
drift_psi_moderate = 0.10
drift_psi_significant = 0.25
min_image_side = 32
# file_size_ratio = 1.1      # files in a folder must be within 1.1x of the typical size (unset: only clear outliers)
max_rows_expensive = 200000  # rows sampled for expensive checks

[gate]
min_score = 80
fail_on = ["critical"]
include_suspected = true
max_warnings = 10
max_missing_fraction = 0.2
forbid = ["leakage.split_overlap"]
```

## Ignoring findings

`ignore` patterns are matched against the issue code, or against the detector name. Use `code:column` to target a single column. Globs are allowed:

| Pattern | Drops |
|---|---|
| `outliers.*` | every outlier finding |
| `missing.high:notes` | the high-missing finding for column `notes` only |
| `types.identifier:*_id` | identifier notes for every column ending in `_id` |
| `leakage` | everything from the `leakage` detector |

Ignored findings are counted in `report.ignored_issues` and noted in the HTML report, so they don't disappear silently.

Unknown keys are rejected, so a typo like `tresholds` fails loudly instead of being ignored.
