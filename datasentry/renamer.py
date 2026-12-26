"""Write a copy of a dataset with consistent, numbered file names.

The original folder or archive is never changed. Files that belong together keep
matching names: an image and its annotation (``12.jpg`` and ``12.txt``), and the
parallel folders used by detection and segmentation datasets (``images/`` with
``labels/`` or ``masks/``). A CSV next to the copy lists every old and new name.
"""

from __future__ import annotations

import csv
import re
import shutil
import string
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ._utils import plural
from .errors import DataSentryError, DatasetNotFoundError
from .io.archive import content_root, extract_zip
from .io.filenames import natural_key, pair_group
from .io.loader import IMAGE_EXTENSIONS, FileEntry, canonical_split, list_files

DEFAULT_PATTERN = "{folder}_{n}"
_TEXT_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".txt", ".xml", ".yaml", ".yml"}
_MAX_SCAN_BYTES = 50 << 20


@dataclass
class RenameResult:
    """The planned (or written) names."""

    names: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    output: Path | None = None
    mapping: Path | None = None

    @property
    def renamed(self) -> dict[str, str]:
        return {old: new for old, new in self.names.items() if old != new}


def _check_pattern(pattern: str) -> None:
    try:
        fields = {name for _, name, _, _ in string.Formatter().parse(pattern) if name is not None}
        pattern.format(folder="f", split="s", n="1")
    except (ValueError, KeyError, IndexError, AttributeError) as exc:
        raise DataSentryError(f"Invalid name pattern {pattern!r}.",
                              hint="Use {folder}, {split} and {n}, e.g. \"{folder}_{n}\".") from exc
    if "n" not in fields:
        raise DataSentryError("The name pattern must contain {n}, the file number.")
    if re.search(r'[\\/:*?"<>|]', pattern):
        raise DataSentryError("The name pattern cannot contain any of \\ / : * ? \" < > |")


def _clean(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_.") or "data"


def plan_names(files: list[FileEntry], dataset_name: str, pattern: str = DEFAULT_PATTERN,
               start: int = 1) -> tuple[dict[str, str], list[str]]:
    """Old path -> new path for every file, and warnings about files that may no longer match."""
    _check_pattern(pattern)
    names = {f.path: f.path for f in files}
    warnings: list[str] = []
    groups: dict[str, list[FileEntry]] = defaultdict(list)
    for f in files:
        groups[pair_group(f.folder)].append(f)
    for group, members in groups.items():
        images = [f for f in members if f.extension in IMAGE_EXTENSIONS]
        main = images or [f for f in members if f.is_table]
        if not main:  # audio, text, ...: number the most common type
            by_ext: dict[str, list[FileEntry]] = defaultdict(list)
            for f in members:
                by_ext[f.extension].append(f)
            main = max(by_ext.values(), key=len)
        stems = sorted({f.stem for f in main}, key=natural_key)
        if len(stems) < 2 or (not images and all(canonical_split(s) for s in stems)):
            continue  # a single file, or train.csv / test.csv, whose names carry meaning
        by_folder: dict[str, set[str]] = defaultdict(set)
        for f in main:
            by_folder[f.folder].add(f.stem)
        if len({frozenset(s) for s in by_folder.values()}) > 1:
            warnings.append(f"The folders {', '.join(sorted(by_folder))} do not contain the same file names, "
                            "so some files may have no partner.")
        parts = [p for p in group.split("/") if p]
        split = next((s for p in parts if (s := canonical_split(p))), "data")
        folder = _clean(parts[-1] if parts else dataset_name)
        width = max(4, len(str(start + len(stems) - 1)))
        new_stem = {
            stem: pattern.format(folder=folder, split=split, n=f"{i:0{width}d}")
            for i, stem in enumerate(stems, start)
        }
        main_names = {PurePosixPath(f.path).name: f.stem for f in main}
        for f in members:
            name = PurePosixPath(f.path).name
            if f.stem in new_stem:
                stem = f.stem
            elif f.stem in main_names:  # photo.jpg.json next to photo.jpg
                stem = main_names[f.stem]
            else:
                continue
            new = new_stem[stem] + name[len(stem):]
            names[f.path] = f"{f.folder}/{new}" if f.folder else new
    if len({n.lower() for n in names.values()}) != len(names):
        raise DataSentryError("Two files would get the same name.", hint="Use a different --pattern.")
    return names, warnings


def _mentions(root: Path, files: list[FileEntry], names: dict[str, str]) -> list[str]:
    """Files that refer to old file names in their content."""
    old = [PurePosixPath(o).name for o, n in names.items() if o != n][:50]
    if not old:
        return []
    found = []
    for f in files:
        if f.extension not in _TEXT_EXTENSIONS or f.bytes > _MAX_SCAN_BYTES:
            continue
        own = PurePosixPath(f.path).name
        text = (root / f.path).read_text(encoding="utf-8", errors="ignore")
        if any(name in text for name in old if name != own):
            found.append(f.path)
    return found


def rename(source: str | Path, output: str | Path | None = None, *, pattern: str = DEFAULT_PATTERN,
           start: int = 1, dry_run: bool = False) -> RenameResult:
    """Copy ``source`` (a folder or .zip) to ``output`` with consistent file names.

    ``output`` may be a folder or end in ``.zip``; it must not exist yet. ``pattern``
    can use ``{folder}``, ``{split}`` and ``{n}``.
    """
    src = Path(source).expanduser()
    if not src.exists():
        raise DatasetNotFoundError(f"Path not found: {src}")
    is_zip = src.is_file() and src.suffix.lower() == ".zip"
    if not src.is_dir() and not is_zip:
        raise DataSentryError("rename works on a folder or a .zip file.")
    if start < 0:
        raise DataSentryError("The first number cannot be negative.")
    out = Path(output).expanduser() if output else None
    if not dry_run:
        if out is None:
            raise DataSentryError("Say where to write the renamed copy.")
        if out.exists():
            raise DataSentryError(f"{out} already exists.", hint="Choose a new name; nothing is overwritten.")
        if not is_zip and out.resolve().is_relative_to(src.resolve()):
            raise DataSentryError("The copy cannot be written inside the original folder.")
        mapping = out.with_name(out.name + ".names.csv")
        if mapping.exists():
            raise DataSentryError(f"{mapping} already exists.", hint="Move it or choose a different output name.")

    extracted = extract_zip(src)[0] if is_zip else None
    try:
        root = content_root(extracted, IMAGE_EXTENSIONS) if extracted else src
        files = list_files(root)
        if not files:
            raise DataSentryError(f"{src} contains no files.")
        names, warnings = plan_names(files, src.stem if is_zip else src.resolve().name, pattern, start)
        mentions = _mentions(root, files, names)
        if mentions:
            shown = ", ".join(mentions[:3]) + (f" and {len(mentions) - 3} more" if len(mentions) > 3 else "")
            warnings.append(f"{plural(len(mentions), 'file')} mention{'s' if len(mentions) == 1 else ''} the old "
                            f"names inside ({shown}). Update them with the names file.")
        result = RenameResult(names, warnings)
        if dry_run:
            return result
        assert out is not None
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".zip":
            with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
                for old, new in names.items():
                    archive.write(root / old, new)
        else:
            for old, new in names.items():
                (out / new).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / old, out / new)
        with mapping.open("x", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["old_name", "new_name"])
            writer.writerows(names.items())
        result.output, result.mapping = out, mapping
        return result
    finally:
        if extracted:
            shutil.rmtree(extracted, ignore_errors=True)
