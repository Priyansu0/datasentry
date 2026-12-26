"""Load datasets from files, folders and in-memory objects.

Everything is read locally: DataSentry never uploads data anywhere.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import weakref
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .._utils import plural
from ..errors import DatasetLoadError, DatasetNotFoundError, UnsupportedFormatError
from .archive import content_root, extract_zip, list_zip
from .filenames import natural_key, pair_group
from .positions import SourceFile
from .store import FileStore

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
ARCHIVE_EXTENSIONS = {".zip"}
# Above this many files, files with the same columns are read as parts of one table.
MAX_SEPARATE_TABLES = 20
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


@dataclass(frozen=True)
class FileEntry:
    """One file of a multi-file dataset; ``path`` is relative and uses '/'."""

    path: str
    bytes: int

    @property
    def folder(self) -> str:
        return self.path.rpartition("/")[0]

    @property
    def stem(self) -> str:
        return Path(self.path).stem

    @property
    def extension(self) -> str:
        return Path(self.path).suffix.lower()

    @property
    def is_table(self) -> bool:
        return self.extension in TABULAR_EXTENSIONS and self.extension != ".txt"

    @property
    def is_data(self) -> bool:
        return self.is_table or self.extension in IMAGE_EXTENSIONS


def list_files(root: Path) -> list[FileEntry]:
    """Every visible file below ``root``, in natural order (2 before 10)."""
    found = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            p = Path(folder, name)
            if name.startswith(".") or name.lower() in IGNORED_FILES or not p.is_file():
                continue
            found.append(FileEntry(p.relative_to(root).as_posix(), p.stat().st_size))
    return sorted(found, key=lambda f: natural_key(f.path))


@dataclass
class TabularDataset:
    name: str
    splits: dict[str, pd.DataFrame]
    source: str
    is_split: bool = False
    notes: list[str] = field(default_factory=list)
    kind: str = "tabular"
    # The file each split was read from, so findings can name a line or sheet row.
    files: dict[str, SourceFile] = field(default_factory=dict)
    # Set for folders and zip archives.
    data_files: list[FileEntry] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    combined_files: int = 0
    files_root: Path | None = None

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
    data_files: list[FileEntry] = field(default_factory=list)

    @property
    def files_root(self) -> Path:
        return self.root

    @property
    def rows(self) -> int:
        return len(self.items)


@dataclass
class FileDataset:
    """A folder or zip of files that are neither tables nor images: recordings, arrays, raw captures."""

    name: str
    #: The folder the files are in; None when they are read straight from a zip (see ``store``).
    root: Path | None
    source: str
    data_files: list[FileEntry]
    notes: list[str] = field(default_factory=list)
    kind: str = "files"
    store: FileStore | None = None
    #: Folders around everything in a zip ('my-data'), which the relative paths leave out.
    wrapper: str = ""

    def __post_init__(self) -> None:
        if self.store is None and self.root is not None:
            self.store = FileStore(self.root)

    @property
    def files_root(self) -> Path | None:
        return self.root

    @property
    def rows(self) -> int:
        return len(self.data_files)


Dataset = TabularDataset | ImageDataset | FileDataset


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
    return read_table_source(path, sample_rows)[0]


def read_table_source(path: str | Path, sample_rows: int | None = None) -> tuple[pd.DataFrame, SourceFile | None]:
    """Read one tabular file, and describe how it was read when rows can be located in it."""
    path = Path(path)
    sampled = sample_rows is not None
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
                df = pd.read_csv(path, sep=sep, nrows=sample_rows, low_memory=False)
                encoding = "utf-8"
            except UnicodeDecodeError:
                df = pd.read_csv(
                    path, sep=sep, nrows=sample_rows, low_memory=False, encoding="latin-1"
                )
                encoding = "latin-1"
            return df, SourceFile(path, "csv", sep=sep, encoding=encoding, sampled=sampled)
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
    return df, SourceFile(path, "excel", sampled=sampled) if fmt == "excel" else None


def _excel_splits(path: Path) -> dict[str, pd.DataFrame] | None:
    """If a workbook's sheets are named train/test/..., load them as splits."""
    try:
        sheets = pd.ExcelFile(path).sheet_names
    except Exception:  # noqa: BLE001
        return None
    mapped = {s: canonical_split(s) for s in sheets}
    if len(sheets) > 1 and all(mapped.values()) and len(set(mapped.values())) == len(sheets):
        return {mapped[s]: (pd.read_excel(path, sheet_name=s), s) for s in sheets}  # type: ignore[misc]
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
# Folders of analysis output (figures, summaries) that sit next to recordings but are not training data.
OUTPUT_FOLDERS = {"results", "result", "figures", "figure", "figs", "fig", "plots", "plot", "outputs", "output",
                  "reports", "report", "analysis", "screenshots", "visualizations", "visualisations", "viz", "docs"}


def _in_output_folder(f: FileEntry) -> bool:
    return any(part.casefold() in OUTPUT_FOLDERS for part in f.folder.split("/") if part)


def _plain_files(entries: list[FileEntry]) -> tuple[list[FileEntry], list[str]] | None:
    """The files to check and the notes, when ``entries`` hold no images or data tables (else None).

    Figures and summaries in results/, figures/ ... are left out when there are other files,
    so a folder of recordings with a plots/ folder is still checked as recordings.
    """
    kept = [f for f in entries if not _in_output_folder(f)]
    if not kept:
        kept = entries
    if any(f.extension in IMAGE_EXTENSIONS for f in kept):
        return None
    tables = [f.path for f in kept if f.is_table]
    if tables and not _tables_describe_other_files(tables, kept):
        return None
    notes = [_SIDECAR_NOTE if tables else _FILES_NOTE]
    keep = set(kept)
    left_out = sorted({f.folder for f in entries if f not in keep})
    if left_out:
        notes.insert(0, f"Left out {plural(len(entries) - len(kept), 'file')} in "
                        f"{', '.join(d + '/' for d in left_out[:3])}{' …' if len(left_out) > 3 else ''}, "
                        "which look like analysis output rather than data.")
    return kept, notes


def _load_directory(path: Path, sample_rows: int | None) -> Dataset:
    everything = list_files(path)
    if any(_in_output_folder(f) for f in everything):
        plain = _plain_files(everything)
        if plain is not None:
            return FileDataset(name=path.name, root=path, source=str(path), data_files=plain[0], notes=plain[1])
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
    has_images = not tabular and any(
        p.suffix.lower() in IMAGE_EXTENSIONS for p in path.rglob("*") if p.is_file()
    )
    if not tabular and not has_images:  # tables in ordinary sub-folders
        tabular = [path / f.path for f in everything if f.is_table]
    if tabular and _tables_describe_other_files([p.relative_to(path).as_posix() for p in tabular], everything):
        return FileDataset(name=path.name, root=path, source=str(path), data_files=everything, notes=[_SIDECAR_NOTE])
    if tabular:
        splits: dict[str, pd.DataFrame] = {}
        files: dict[str, SourceFile] = {}
        named = {p: canonical_split(p.stem) or canonical_split(p.parent.name) for p in tabular}
        is_split = all(named.values()) and len(set(named.values())) == len(tabular)
        notes = []
        unreadable: list[str] = []
        stems = Counter(p.stem for p in tabular)
        for p in tabular:
            rel = p.relative_to(path)
            key = named[p] if is_split else p.stem if stems[p.stem] == 1 else rel.as_posix()
            try:
                df, src = read_table_source(p, sample_rows)
            except DatasetLoadError as exc:
                if is_split or len(tabular) == 1:
                    raise
                unreadable.append(f"{rel.as_posix()}: {exc}")
                continue
            splits[key] = _clean_frame(df)  # type: ignore[index]
            if src is not None:
                files[key] = src  # type: ignore[index]
        if not splits:
            raise DatasetLoadError(f"None of the {len(tabular)} data files in {path.name} could be read.",
                                   hint=unreadable[0])
        combined = 0
        if len(splits) > MAX_SEPARATE_TABLES and not is_split:
            splits, files, combined = _combine_parts(splits, files)
            notes.append(f"{combined:,} files with the same columns were read as parts of one table.")
        if len(splits) > 1 and not is_split:
            notes.append(
                f"Found {len(splits)} {'groups of ' if combined else ''}files that are not named as train/validation/test splits; "
                "each was inspected separately and cross-split leakage checks were skipped."
            )
        ordered = _order_splits(splits)
        return TabularDataset(
            name=path.name, splits=ordered, source=str(path), is_split=is_split, notes=notes, files=files,
            data_files=everything, unreadable=unreadable, combined_files=combined, files_root=path,
        )

    if has_images:
        images = _scan_images(path)
        images.data_files = [f for f in everything if f.is_data]
        return images
    if everything:  # audio, arrays, radar captures ...: only the file checks apply
        return FileDataset(name=path.name, root=path, source=str(path), data_files=everything, notes=[_FILES_NOTE])
    raise UnsupportedFormatError(
        f"{path} contains no files.",
        hint="DataSentry reads CSV, TSV, Excel, Parquet, JSON/JSONL files, image folders and folders of other files.",
    )


def _tables_describe_other_files(tables: list[str], files: list[FileEntry]) -> bool:
    """True when most tables (relative paths) are settings or labels for other files with the same name."""
    others = {(pair_group(f.folder), f.stem) for f in files if not f.is_data}
    if not others:
        return False
    partners = sum((pair_group(t.folder), t.stem) in others for t in (FileEntry(rel, 0) for rel in tables))
    return partners * 2 >= len(tables)


def _combine_parts(
    splits: dict[str, pd.DataFrame], files: dict[str, SourceFile]
) -> tuple[dict[str, pd.DataFrame], dict[str, SourceFile], int]:
    """Join tables that have the same columns; the rest stay separate."""
    groups: dict[frozenset[str], list[str]] = {}
    for key, df in splits.items():
        groups.setdefault(frozenset(df.columns), []).append(key)
    out: dict[str, pd.DataFrame] = {}
    combined = 0
    for keys in groups.values():
        if len(keys) == 1:
            out[keys[0]] = splits[keys[0]]
            continue
        keys.sort(key=natural_key)
        combined += len(keys)
        name = "data" if len(groups) == 1 else f"{keys[0]} … {keys[-1]}"
        out[name] = pd.concat([splits[k] for k in keys], ignore_index=True, sort=False)
    return out, {k: v for k, v in files.items() if k in out and out[k] is splits.get(k)}, combined


_FILES_NOTE = "No tables or images were found, so only file sizes, names, types and contents were checked."
_SIDECAR_NOTE = ("The tables here describe other files (capture_1.json next to capture_1.bin), so the files "
                 "themselves were checked: sizes, names, types, contents and missing partners.")


def _zip_of_files(path: Path, name: str | None) -> FileDataset | None:
    """A zip without images or data tables, read in place: nothing is extracted."""
    listing = list_zip(path, IGNORED_FILES)
    entries = sorted((FileEntry(rel, size) for rel, (_, size) in listing.files.items()),
                     key=lambda f: natural_key(f.path))
    plain = _plain_files(entries)
    if plain is None:
        return None
    store = FileStore(archive=path, members={rel: member for rel, (member, _) in listing.files.items()})
    return FileDataset(
        name=name or path.stem, root=None, source=str(path), data_files=plain[0], store=store,
        wrapper=listing.wrapper, notes=listing.notes + plain[1],
    )


def _load_zip(path: Path, *, name: str | None, sample_rows: int | None) -> Dataset:
    files = _zip_of_files(path, name)
    if files is not None:
        return files
    root, notes = extract_zip(path)
    try:
        ds = _load_directory(content_root(root, IMAGE_EXTENSIONS), sample_rows)
    except UnsupportedFormatError as exc:
        shutil.rmtree(root, ignore_errors=True)
        raise UnsupportedFormatError(f"No supported data files found in {path.name}.", hint=exc.hint) from exc
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    # Images and row positions are read later, so the files live as long as the dataset.
    weakref.finalize(ds, shutil.rmtree, root, ignore_errors=True)
    ds.name, ds.source = name or path.stem, str(path)
    ds.notes = notes + ds.notes
    return ds


def _order_splits(splits: dict[str, Any]) -> dict[str, Any]:
    order = {"train": 0, "validation": 1, "test": 2}
    return dict(sorted(splits.items(), key=lambda kv: (order.get(kv[0], 9), kv[0])))


# ---------------------------------------------------------------------------- public
# ---------------------------------------------------------------------------- other sources
SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}
_DB_URL = re.compile(r"^[a-z][a-z0-9+]*://", re.I)


def _from_frames(frames: dict[str, pd.DataFrame], name: str, source: str) -> TabularDataset:
    ds = load(frames, name=name)
    assert isinstance(ds, TabularDataset)
    ds.source = source
    return ds


def _load_sqlite(path: Path, table: str | None, *, name: str | None, sample_rows: int | None) -> TabularDataset:
    import sqlite3

    limit = f" LIMIT {int(sample_rows)}" if sample_rows else ""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        )]
        if table:
            if table not in tables:
                raise DatasetLoadError(f"Table '{table}' not found in {path.name}.",
                                       hint="Tables: " + ", ".join(tables))
            chosen = [table]
        elif len(tables) == 1 or all(canonical_split(t) for t in tables):
            chosen = tables
        else:
            raise DatasetLoadError(
                f"{path.name} has {len(tables)} tables; say which one to inspect.",
                hint=f"For example: datasentry inspect '{path}::{tables[0] if tables else 'table'}'. "
                "Tables: " + ", ".join(tables[:20]),
            )
        if not chosen:
            raise DatasetLoadError(f"{path.name} contains no tables.")
        frames = {t: pd.read_sql_query(f'SELECT * FROM "{t}"{limit}', conn) for t in chosen}
    return _from_frames(frames, name or (table or path.stem), f"{path}" + (f"::{table}" if table else ""))


def _load_remote(source: str, *, name: str | None, sample_rows: int | None) -> Dataset | None:
    """URLs, Hugging Face datasets and database URLs; None if ``source`` is a local path."""
    if source.startswith(("http://", "https://")):
        import tempfile
        import urllib.parse
        import urllib.request

        filename = Path(urllib.parse.urlparse(source).path).name or "download.csv"
        tmp = Path(tempfile.mkdtemp(prefix="datasentry-"))
        try:
            target = tmp / filename
            try:
                with urllib.request.urlopen(source, timeout=60) as resp, open(target, "wb") as fh:  # noqa: S310
                    shutil.copyfileobj(resp, fh)
            except OSError as exc:
                raise DatasetLoadError(f"Could not download {source}: {exc}") from exc
            if target.suffix.lower() not in TABULAR_EXTENSIONS.keys() | ARCHIVE_EXTENSIONS:
                raise UnsupportedFormatError(f"Cannot tell the file type of {source}.",
                                             hint="Use a URL that ends in .csv, .zip, .parquet, .json, .xlsx ...")
            ds = load(target, name=name or target.stem, sample_rows=sample_rows)
            ds.source = source
            if isinstance(ds, TabularDataset):
                ds.files = {}  # the downloaded copy is deleted below, so there is no file to point at
            return ds
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if source.startswith("hf://"):
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DatasetLoadError("Hugging Face datasets need the 'datasets' package.",
                                   hint="pip install datasets") from exc
        ref = source[5:]
        repo, _, config_name = ref.partition("::")
        try:
            data = load_dataset(repo, config_name or None)
        except Exception as exc:  # noqa: BLE001 - surface the library's message
            raise DatasetLoadError(f"Could not load Hugging Face dataset '{repo}': {exc}") from exc
        if hasattr(data, "items"):
            frames = {k: v.to_pandas() for k, v in data.items()}
        else:
            frames = {"data": data.to_pandas()}
        if sample_rows:
            frames = {k: v.head(sample_rows) for k, v in frames.items()}
        return _from_frames(frames, name or repo.split("/")[-1], source)
    if _DB_URL.match(source) and not source.startswith("file://"):
        url, _, table = source.partition("::")
        if not table:
            raise DatasetLoadError("Say which table to read.",
                                   hint="Append '::table', e.g. postgresql://host/db::customers")
        try:
            import sqlalchemy  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise DatasetLoadError("Database URLs need SQLAlchemy and a driver.",
                                   hint="pip install sqlalchemy psycopg2-binary  (for PostgreSQL)") from exc
        try:
            df = pd.read_sql_table(table, url) if not sample_rows else pd.read_sql_query(
                f"SELECT * FROM {table} LIMIT {int(sample_rows)}", url)
        except Exception as exc:  # noqa: BLE001
            raise DatasetLoadError(f"Could not read table '{table}': {exc}") from exc
        return _from_frames({table: df}, name or table, f"{url.split('@')[-1]}::{table}")
    return None


def load(source: Any, *, name: str | None = None, sample_rows: int | None = None) -> Dataset:
    """Load anything DataSentry understands.

    ``source`` may be a path (file or folder), a pandas DataFrame, a polars
    DataFrame, or a dict mapping split names to DataFrames.
    """
    if isinstance(source, (TabularDataset, ImageDataset, FileDataset)):
        return source
    if isinstance(source, pd.DataFrame):
        df = source.head(sample_rows) if sample_rows else source
        return TabularDataset(name=name or "dataframe", splits={"data": _clean_frame(df.copy())}, source="<DataFrame>")
    if hasattr(source, "keys") and hasattr(source, "items") and not isinstance(source, dict) and all(
        hasattr(v, "to_pandas") for v in source.values()
    ):  # e.g. a Hugging Face DatasetDict
        source = {k: v.to_pandas() for k, v in source.items()}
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

    if isinstance(source, str):
        remote = _load_remote(source, name=name, sample_rows=sample_rows)
        if remote is not None:
            return remote
    table = None
    if isinstance(source, str) and "::" in source:
        source, table = source.rsplit("::", 1)
    path = Path(source).expanduser()
    if not path.exists():
        raise DatasetNotFoundError(f"Path not found: {path}")
    if path.suffix.lower() in SQLITE_EXTENSIONS or table:
        return _load_sqlite(path, table, name=name, sample_rows=sample_rows)
    if path.is_dir():
        ds = _load_directory(path, sample_rows)
        if name:
            ds.name = name
        return ds
    if path.suffix.lower() in ARCHIVE_EXTENSIONS:
        return _load_zip(path, name=name, sample_rows=sample_rows)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        raise UnsupportedFormatError(
            f"{path.name} is a single image.", hint="Point DataSentry at the folder that contains your images."
        )
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        excel = _excel_splits(path)
        if excel:
            return TabularDataset(
                name=name or path.stem,
                splits=_order_splits({k: _clean_frame(v) for k, (v, _) in excel.items()}),
                source=str(path),
                is_split=True,
                files={k: SourceFile(path, "excel", sheet=sheet) for k, (_, sheet) in excel.items()},
            )
    df, src = read_table_source(path, sample_rows)
    return TabularDataset(
        name=name or path.stem, splits={"data": _clean_frame(df)}, source=str(path),
        files={"data": src} if src is not None else {},
    )
