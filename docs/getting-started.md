# Getting started

## Install

```bash
pip install "datasentry @ git+https://github.com/Priyansu0/datasentry"            # core: CSV, Excel, JSON, images
pip install "datasentry[parquet] @ git+https://github.com/Priyansu0/datasentry"   # + Parquet / Feather
pip install "datasentry[dashboard] @ git+https://github.com/Priyansu0/datasentry" # + web dashboard
pip install "datasentry[all] @ git+https://github.com/Priyansu0/datasentry"       # everything except PyTorch
```

DataSentry supports Python 3.10–3.13 on Linux, macOS and Windows.

## Inspect a file

```bash
datasentry inspect data.csv
```

This prints a summary and writes `datasentry-report.html`. Add `--open` to open the report straight away, or `-v` to see explanations and fixes in the terminal.

If your label column isn't called `label`, `target`, `class`, `y` or similar, tell DataSentry which one it is:

```bash
datasentry inspect data.csv --target churned
```

## Inspect train/test splits

Put the splits in one folder and point DataSentry at the folder:

```
data/
├── train.csv
├── valid.csv
└── test.csv
```

```bash
datasentry inspect data/ --target label
```

Files whose names contain `train`, `val`/`valid`/`dev` or `test`/`holdout` are recognised as splits, and cross-split leakage checks run automatically.

## Inspect an image dataset

```
images/
├── train/
│   ├── cat/ *.jpg
│   └── dog/ *.jpg
└── test/
    ├── cat/
    └── dog/
```

```bash
datasentry inspect images/
```

## Try the examples

```bash
datasentry demo                                     # sample data + a first report, in seconds
```

or generate the samples into `examples/data` and explore them one by one:

```bash
python examples/generate_datasets.py
datasentry inspect examples/data/customers.csv     # messy table
datasentry fix examples/data/customers.csv         # ... and clean it
datasentry inspect examples/data/support_tickets.csv   # personal data in text
datasentry inspect examples/data/chat_finetune.jsonl   # LLM fine-tuning file
datasentry inspect examples/data/flowers_noisy.csv     # mislabelled rows
datasentry inspect examples/data/loans             # leaky train/test split
datasentry inspect examples/data/shapes            # broken image dataset
datasentry compare examples/data/customers.csv examples/data/customers_v2.csv
```

Next: [Tutorial 1 — your first inspection](tutorials/01-first-inspection.md).
