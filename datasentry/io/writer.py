"""Write DataFrames back to disk in the format implied by the file extension."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..errors import DatasetLoadError, UnsupportedFormatError

WRITERS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".txt": "csv",
    ".xlsx": "excel",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".feather": "feather",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
}


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    fmt = WRITERS.get(path.suffix.lower())
    if fmt is None:
        raise UnsupportedFormatError(
            f"Cannot write '{path.suffix}' files.", hint="Use one of: " + ", ".join(sorted(WRITERS))
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if fmt == "csv":
            df.to_csv(path, index=False)
        elif fmt == "tsv":
            df.to_csv(path, index=False, sep="\t")
        elif fmt == "excel":
            df.to_excel(path, index=False)
        elif fmt == "parquet":
            df.to_parquet(path, index=False)
        elif fmt == "feather":
            df.reset_index(drop=True).to_feather(path)
        elif fmt == "jsonl":
            df.to_json(path, orient="records", lines=True, date_format="iso")
        else:
            df.to_json(path, orient="records", date_format="iso", indent=2)
    except ImportError as exc:
        raise DatasetLoadError(
            f"Writing {path.name} needs an optional dependency: {exc}",
            hint="Parquet and Feather need pyarrow: pip install pyarrow",
        ) from exc
    return path


def read_code(path: str | Path) -> str:
    """The pandas expression a standalone script uses to read ``path``."""
    p = Path(path)
    name = repr(p.name)
    suffix = p.suffix.lower()
    if suffix in (".tsv", ".tab"):
        return f"pd.read_csv({name}, sep='\\t')"
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return f"pd.read_excel({name})"
    if suffix in (".parquet", ".pq"):
        return f"pd.read_parquet({name})"
    if suffix == ".feather":
        return f"pd.read_feather({name})"
    if suffix in (".jsonl", ".ndjson"):
        return f"pd.read_json({name}, lines=True)"
    if suffix == ".json":
        return f"pd.read_json({name})"
    return f"pd.read_csv({name}, sep=None, engine='python')"


def write_code(path: str | Path) -> str:
    p = Path(path)
    name = repr(p.name)
    fmt = WRITERS.get(p.suffix.lower(), "csv")
    return {
        "csv": f"df.to_csv({name}, index=False)",
        "tsv": f"df.to_csv({name}, index=False, sep='\\t')",
        "excel": f"df.to_excel({name}, index=False)",
        "parquet": f"df.to_parquet({name}, index=False)",
        "feather": f"df.reset_index(drop=True).to_feather({name})",
        "jsonl": f"df.to_json({name}, orient='records', lines=True, date_format='iso')",
        "json": f"df.to_json({name}, orient='records', date_format='iso', indent=2)",
    }[fmt]
