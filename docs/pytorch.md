# PyTorch

```python
from datasentry.integrations.pytorch import inspect_torch_dataset, check_before_training

report = inspect_torch_dataset(train_ds, max_samples=10_000, class_names=train_ds.classes)
report.to_html("train_ds.html")

# Fail fast at the top of a training script
check_before_training(train_ds, min_score=80, fail_on=["critical"])
```

Any map-style dataset works (`__len__` + `__getitem__`), including `torchvision.datasets.ImageFolder`, `TensorDataset` and your own classes. A `DataLoader` is unwrapped to its dataset. Items can be:

- `(input, label)` tuples;
- dicts with an input key (`image`, `input`, `x`, `pixel_values`, `input_ids`, …) and a label key (`label`, `target`, `y`, …);
- bare inputs (no label checks).

Tensors are converted with `.detach().cpu().numpy()`. NumPy arrays work as they are, so PyTorch itself is optional.

## What is checked

| Check | Why |
|---|---|
| Items that raise in `__getitem__` | a single bad item crashes an epoch |
| NaN / Inf in inputs | turns the loss into NaN |
| Inconsistent shapes and dtypes | the default `collate_fn` cannot stack them |
| Inconsistent value scale | some inputs normalised, others in 0–255 |
| Constant inputs | usually loading failures |
| Duplicate inputs | over-weighting and potential leakage |
| Label balance and rare classes | same rules as tabular targets |

A random sample of `max_samples` items is inspected (seeded, so results are reproducible). Transforms run as part of `__getitem__`, so you are checking what the model actually sees.
