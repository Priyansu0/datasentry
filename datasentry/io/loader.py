"""Load datasets from files, folders and in-memory objects.

Everything is read locally: DataSentry never uploads data anywhere.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..errors import DatasetLoadError, DatasetNotFoundError, UnsupportedFormatError

TABULAR_EXTENSIONS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".txt": "csv",
    ".xlsx": "excel",
    ".xlsm": "excel",
    ".xls": "excel",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".feather": "feather",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
IGNORED_FILES = {".ds_store", "thumbs.db", "desktop.ini"}

_SPLIT_ALIASES = {
    "train": ("train", "training", "trn"),
    "validation": ("val", "valid", "validation", "dev", "eval"),
    "test": ("test", "testing", "holdout", "tst"),
}


def canonical_split(name: str) -> str | None:
    """Map 'churn_train', 'Training', 'valid' ... to train / validation / test."""
    lowered = name.lower()
    for canonical, aliases in _SPLIT_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(^|[_\-. ]){alias}($|[_\-. ])", lowered):
                return canonical
    return None


@dataclass
class TabularDataset:
    name: str
    splits: dict[str, pd.DataFrame]
    source: str
    is_split: bool = False
    notes: list[str] = field(default_factory=list)
    kind: str = "tabular"

    @property
    def rows(self) -> int:
        return sum(len(df) for df in self.splits.values())

    def combined(self) -> pd.DataFrame:
        if len(self.splits) == 1:
            return next(iter(self.splits.values()))
        return pd.concat(list(self.splits.values()), ignore_index=True, sort=False)


@dataclass
class ImageItem:
    path: Path
    split: str
    label: str | None


@dataclass
class ImageDataset:
    name: str
    root: Path
    items: list[ImageItem]
    source: str
    is_split: bool = False
    non_image_files: list[str] = field(default_factory=list)
    empty_class_dirs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    kind: str = "image"

    @property
    def rows(self) -> int:
        return len(self.items)


Dataset = TabularDataset | ImageDataset


# ---------------------------------------------------------------------------- files
def _sniff_delimiter(path: Path, default: str) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            sample = fh.read(65536)
        if not sample.strip():
            return default
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except (csv.Error, OSError):
        return default


def read_table(path: str | Path, sample_rows: int | None = None) -> pd.DataFrame:
    """Read one tabular file into a DataFrame."""
    path = Path(path)
    fmt = TABULAR_EXTENSIONS.get(path.suffix.lower())
    if fmt is None:
        raise UnsupportedFormatError(
            f"Unsupported file type '{path.suffix}' for {path.name}.",
            hint="Supported: " + ", ".join(sorted(TABULAR_EXTENSIONS)),
        )
    try:
        if fmt in ("csv", "tsv"):
            sep = _sniff_delimiter(path, "\t" if fmt == "tsv" else ",")
            try:
                return pd.read_csv(path, sep=sep, nrows=sample_rows, low_memory=False)
            except UnicodeDecodeError:
                return pd.read_csv(
                    path, sep=sep, nrows=sample_rows, low_memory=False, encoding="latin-1"
                )
        if fmt == "excel":
            df = pd.read_excel(path, sheet_name=0)
        elif fmt == "parquet":
            df = pd.read_parquet(path)
        elif fmt == "feather":
            df = pd.read_feather(path)
        elif fmt == "jsonl":
            df = pd.read_json(path, lines=True, nrows=sample_rows)
        else:
            try:
                df = pd.read_json(path)
            except ValueError:
                df = pd.read_json(path, lines=True)
    except ImportError as exc:
        raise DatasetLoadError(
            f"Reading {path.name} needs an optional dependency: {exc}",
            hint="Parquet and Feather need pyarrow: pip install pyarrow",
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError(f"{path.name} is empty.") from exc
    except (ValueError, pd.errors.ParserError, OSError) as exc:
        raise DatasetLoadError(f"Could not parse {path.name}: {exc}") from exc
    if sample_rows is not None:
        df = df.head(sample_rows)
    return df


def _excel_splits(path: Path) -> dict[str, pd.DataFrame] | None:
    """If a workbook's sheets are named train/test/..., load them as splits."""
    try:
        sheets = pd.ExcelFile(path).sheet_names
    except Exception:  # noqa: BLE001
        return None
    mapped = {s: canonical_split(s) for s in sheets}
    if len(sheets) > 1 and all(mapped.values()) and len(set(mapped.values())) == len(sheets):
        return {mapped[s]: pd.read_excel(path, sheet_name=s) for s in sheets}  # type: ignore[misc]
    return None


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c) for c in df.columns]
    return df


# ---------------------------------------------------------------------------- images
def _scan_images(root: Path) -> ImageDataset:
    items: list[ImageItem] = []
    non_images: list[str] = []
    seen_class_dirs: set[Path] = set()
    for p in sorted(root.rglob("*")):
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.is_dir():
            continue
        if p.name.lower() in IGNORED_FILES:
            continue
        rel = p.relative_to(root)
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            non_images.append(str(rel))
            continue
        parts = list(rel.parts[:-1])
        split = "data"
        if parts and canonical_split(parts[0]):
            split = canonical_split(parts[0]) or "data"
            parts = parts[1:]
        label = parts[0] if parts else None
        if label is not None:
            seen_class_dirs.add(p.parent)
        items.append(ImageItem(path=p, split=split, label=label))

    # Class folders that exist but contain no images.
    empty: list[str] = []
    is_split = any(i.split != "data" for i in items)
    level_roots = (
        [d for d in root.iterdir() if d.is_dir() and canonical_split(d.name)] if is_split else [root]
    )
    for base in level_roots:
        for d in base.iterdir():
            if (
                d.is_dir() and not d.name.startswith(".")
                and not any(f.suffix.lower() in IMAGE_EXTENSIONS for f in d.rglob("*"))
            ):
                empty.append(str(d.relative_to(root)))
    return ImageDataset(
        name=root.name,
        root=root,
        items=items,
        source=str(root),
        is_split=is_split,
        non_image_files=non_images,
        empty_class_dirs=empty,
    )


# ---------------------------------------------------------------------------- folders
def _load_directory(path: Path, sample_rows: int | None) -> Dataset:
    tabular = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in TABULAR_EXTENSIONS and not p.name.startswith(".")
        and p.suffix.lower() != ".txt"
    )
    # Also accept data/train/*.csv style split folders with exactly one file each.
    if not tabular:
        for sub in sorted(d for d in path.iterdir() if d.is_dir() and canonical_split(d.name)):
            files = [f for f in sub.iterdir() if f.suffix.lower() in TABULAR_EXTENSIONS and f.suffix.lower() != ".txt"]
            has_images = any(f.suffix.lower() in IMAGE_EXTENSIONS for f in sub.rglob("*"))
            if len(files) == 1 and not has_images:
                tabular.append(files[0])
    if tabular:
        splits: dict[str, pd.DataFrame] = {}
        named = {p: canonical_split(p.stem) or canonical_split(p.parent.name) for p in tabular}
        is_split = all(named.values()) and len(set(named.values())) == len(tabular)
        notes = []
        for p in tabular:
            key = named[p] if is_split else p.stem
            splits[key] = _clean_frame(read_table(p, sample_rows))  # type: ignore[index]
        if len(tabular) > 1 and not is_split:
            notes.append(
                f"Found {len(tabular)} files that are not named as train/validation/test splits; "
                "each was inspected separately and cross-split leakage checks were skipped."
            )
        ordered = _order_splits(splits)
        return TabularDataset(
            name=path.name, splits=ordered, source=str(path), is_split=is_split, notes=notes
        )

    has_images = any(
        p.suffix.lower() in IMAGE_EXTENSIONS for p in path.rglob("*") if p.is_file()
    )
    if has_images:
        return _scan_images(path)
    raise UnsupportedFormatError(
        f"No supported data files found in {path}.",
        hint="DataSentry reads CSV, TSV, Excel, Parquet, JSON/JSONL files and image folders.",
    )


def _order_splits(splits: dict[str, Any]) -> dict[str, Any]:
    order = {"train": 0, "validation": 1, "test": 2}
    return dict(sorted(splits.items(), key=lambda kv: (order.get(kv[0], 9), kv[0])))


# ---------------------------------------------------------------------------- public
def load(source: Any, *, name: str | None = None, sample_rows: int | None = None) -> Dataset:
    """Load anything DataSentry understands.

    ``source`` may be a path (file or folder), a pandas DataFrame, a polars
    DataFrame, or a dict mapping split names to DataFrames.
    """
    if isinstance(source, (TabularDataset, ImageDataset)):
        return source
    if isinstance(source, pd.DataFrame):
        df = source.head(sample_rows) if sample_rows else source
        return TabularDataset(name=name or "dataframe", splits={"data": _clean_frame(df.copy())}, source="<DataFrame>")
    if hasattr(source, "to_pandas") and not isinstance(source, (str, Path, dict)):
        return load(source.to_pandas(), name=name or "dataframe", sample_rows=sample_rows)
    if isinstance(source, dict):
        frames = {}
        for key, value in source.items():
            if hasattr(value, "to_pandas") and not isinstance(value, pd.DataFrame):
                value = value.to_pandas()
            if not isinstance(value, pd.DataFrame):
                raise UnsupportedFormatError(
                    f"Split '{key}' is a {type(value).__name__}, expected a DataFrame."
                )
            frames[str(key)] = _clean_frame(value.copy())
        if not frames:
            raise DatasetLoadError("The dict of splits is empty.")
        named = {k: canonical_split(k) for k in frames}
        is_split = len(frames) > 1 and all(named.values()) and len(set(named.values())) == len(frames)
        if is_split:
            frames = {named[k]: v for k, v in frames.items()}  # type: ignore[misc]
        return TabularDataset(
            name=name or "dataframes", splits=_order_splits(frames), source="<dict of DataFrames>",
            is_split=is_split,
        )
    if not isinstance(source, (str, Path)):
        raise UnsupportedFormatError(
            f"Cannot inspect an object of type {type(source).__name__}.",
            hint="Pass a file path, folder, DataFrame, or dict of DataFrames. "
            "For PyTorch datasets use datasentry.integrations.pytorch.inspect_torch_dataset().",
        )

    path = Path(source).expanduser()
    if not path.exists():
        raise DatasetNotFoundError(f"Path not found: {path}")
    if path.is_dir():
        ds = _load_directory(path, sample_rows)
        if name:
            ds.name = name
        return ds
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        raise UnsupportedFormatError(
            f"{path.name} is a single image.", hint="Point DataSentry at the folder that contains your images."
        )
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        excel = _excel_splits(path)
        if excel:
            return TabularDataset(
                name=name or path.stem,
                splits=_order_splits({k: _clean_frame(v) for k, v in excel.items()}),
                source=str(path),
                is_split=True,
            )
    df = _clean_frame(read_table(path, sample_rows))
    return TabularDataset(name=name or path.stem, splits={"data": df}, source=str(path))
