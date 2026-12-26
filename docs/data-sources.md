# Data sources

Wherever your data lives, DataSentry reads it into memory on your machine and inspects it there.

| Source | Example | Notes |
|---|---|---|
| File | `data.csv`, `data.parquet`, `data.xlsx`, `data.jsonl` | CSV delimiters are detected automatically; Latin-1 files are handled |
| Folder of splits | `./data` with `train.csv`, `valid.csv`, `test.csv` | also `train/` `test/` sub-folders and Excel sheets named after splits |
| Image folder | `./images` with `class/img.jpg` or `split/class/img.jpg` | see [Image datasets](images.md) |
| Zip archive | `data.zip` | tables, splits, an image folder or any other files inside; extracted to a temporary folder that is deleted afterwards |
| Folder of other files | `./captures` with `.bin`, `.npy`, `.wav` ... | only the [file checks](file-names-and-sizes.md) run: sizes, names, types and missing partner files |
| SQLite | `shop.db`, `"shop.db::orders"` | a single table is read directly; tables named `train`/`test` become splits; otherwise name the table after `::` |
| Database URL | `"postgresql://user@host/db::orders"` | any SQLAlchemy URL; needs `pip install sqlalchemy` and a driver |
| Web URL | `https://example.com/data.csv` | downloaded to a temporary file, inspected, then deleted |
| Hugging Face | `hf://imdb`, `hf://glue::sst2` | needs `pip install datasets`; `::` selects a configuration |
| DataFrame | `datasentry.inspect(df)` | pandas or polars |
| Splits in memory | `datasentry.inspect({"train": a, "test": b})` | also Hugging Face `DatasetDict` |
| PyTorch | `inspect_torch_dataset(ds)` | see [PyTorch](pytorch.md) |

A zip or folder with many files also gets [file checks](file-names-and-sizes.md) on sizes, names and types. More than 20 tables with the same columns are read as parts of one table.

Quote sources that contain `::` or `?` in your shell.

## Large tables

- `--sample N` (or `sample_rows=N`) reads only the first N rows.
- Database URLs with `--sample` run `SELECT * FROM table LIMIT N`.
- For anything more selective, query it yourself and pass the DataFrame:

```python
import pandas as pd
import datasentry

df = pd.read_sql("SELECT * FROM orders WHERE created_at > '2026-01-01'", engine)
datasentry.inspect(df, target="returned")
```

## Credentials

DataSentry never stores credentials. Database URLs are used only to connect, and only the host, database and table name appear in the report.
