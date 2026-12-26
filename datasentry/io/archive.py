"""Open zip archives safely: extract to a private temporary folder, with limits."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from ..errors import DatasetLoadError

# An archive is refused as a likely "zip bomb" only when it is both large and implausibly compressed.
BOMB_MIN_BYTES = 1 << 30
BOMB_RATIO = 200


def _is_junk(parts: tuple[str, ...]) -> bool:
    return any(p.startswith(".") or p == "__MACOSX" for p in parts)


def extract_zip(path: Path) -> tuple[Path, list[str]]:
    """Extract ``path`` to a new temporary folder; returns the folder and any notes.

    The caller owns the folder and must delete it.
    """
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise DatasetLoadError(f"Could not open {path.name}: {exc}",
                               hint="The archive may be damaged or only partly downloaded.") from exc
    with archive:
        members: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
        for info in archive.infolist():
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            if info.is_dir():
                continue
            if not parts or parts[0] == "/" or ".." in parts or ":" in parts[0]:
                raise DatasetLoadError(
                    f"{path.name} contains an unsafe path: {info.filename!r}.",
                    hint="Files in an archive must stay inside it. Do not extract this zip with other tools either.",
                )
            if _is_junk(parts):
                continue
            if info.flag_bits & 0x1:
                raise DatasetLoadError(f"{path.name} is password protected.",
                                       hint="Extract it yourself and inspect the folder instead.")
            members.append((info, parts))
        if not members:
            raise DatasetLoadError(f"{path.name} contains no files.")

        total = sum(i.file_size for i, _ in members)
        packed = max(1, sum(i.compress_size for i, _ in members))
        if total > BOMB_MIN_BYTES and total / packed > BOMB_RATIO:
            raise DatasetLoadError(f"{path.name} expands to {total / packed:,.0f}× its size and was not opened.",
                                   hint="If you trust it, extract it yourself and inspect the folder.")
        root = Path(tempfile.mkdtemp(prefix="datasentry-zip-"))
        try:
            if total > shutil.disk_usage(root).free:
                raise DatasetLoadError(f"Not enough free disk space to extract {path.name}.")
            clashes = 0
            for info, parts in members:
                target = root.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():  # repeated name, or names differing only by case
                    clashes += 1
                    continue
                with archive.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        except (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError, EOFError) as exc:
            shutil.rmtree(root, ignore_errors=True)
            raise DatasetLoadError(f"Could not extract {path.name}: {exc}") from exc
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
    notes = []
    if clashes:
        notes.append(f"{clashes:,} files in the archive repeat another file's name and were skipped.")
    return root, notes


def content_root(root: Path, image_extensions: set[str]) -> Path:
    """Step into wrapper folders ('my-data/' around everything), but not into a class folder."""
    from .loader import canonical_split

    while True:
        entries = list(root.iterdir())
        if len(entries) != 1 or not entries[0].is_dir() or canonical_split(entries[0].name):
            return root
        if any(f.is_file() and f.suffix.lower() in image_extensions for f in entries[0].iterdir()):
            return root
        root = entries[0]
