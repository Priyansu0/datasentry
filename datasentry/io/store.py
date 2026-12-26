"""Open the files of a dataset by their relative path, from a folder or straight from a zip."""

from __future__ import annotations

import contextlib
import zipfile
from pathlib import Path
from typing import BinaryIO


class FileStore:
    """Reads files by the relative paths in :class:`~datasentry.io.loader.FileEntry`.

    Files in a zip are read from the archive itself, so a large archive is never
    unpacked to disk or memory; only the parts a check needs are read.
    """

    def __init__(self, root: Path | None = None, *, archive: Path | None = None,
                 members: dict[str, str] | None = None) -> None:
        if (root is None) == (archive is None):
            raise ValueError("Give either a folder or an archive")
        self.root = root
        self.archive = archive
        self._members = members or {}
        self._zip: zipfile.ZipFile | None = None

    def open(self, path: str) -> BinaryIO:
        """Open the file at ``path`` (relative, '/'-separated) for binary reading; OSError if it cannot be."""
        if self.root is not None:
            return (self.root / path).open("rb")
        try:
            if self._zip is None:
                assert self.archive is not None
                self._zip = zipfile.ZipFile(self.archive)
            return self._zip.open(self._members.get(path, path))  # type: ignore[return-value]
        except (zipfile.BadZipFile, KeyError, RuntimeError, NotImplementedError) as exc:
            raise OSError(f"Could not read {path} from {self.archive}: {exc}") from exc

    def checksum(self, path: str) -> int | None:
        """The CRC-32 a zip stores for each file (free to read), or None for a folder."""
        if self.archive is None:
            return None
        with self.open(path):  # opens the archive and checks the member exists
            pass
        assert self._zip is not None
        return self._zip.getinfo(self._members.get(path, path)).CRC

    def read_head(self, path: str, size: int = 4096) -> bytes:
        with self.open(path) as fh:
            return fh.read(size)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def __del__(self) -> None:  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()
