"""Detector base class, contexts and the plugin registry.

A detector is a small, independent class that looks at one aspect of a
dataset and returns a list of :class:`~datasentry.models.Issue`. To add a
check, subclass :class:`Detector`, decorate it with :func:`register`, and
either import it before calling ``inspect()`` or expose it through the
``datasentry.detectors`` entry point group.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd

from ..models import Category, Confidence, Issue, Severity

if TYPE_CHECKING:
    from ..config import Config
    from ..io.loader import FileDataset, FileEntry, ImageDataset, TabularDataset
    from ..io.store import FileStore
    from ..models import ColumnProfile, SplitProfile


@dataclass
class SplitContext:
    """Everything a split-level detector needs."""

    df: pd.DataFrame
    split: str
    profile: SplitProfile
    target: str | None
    config: Config
    dataset: TabularDataset
    id_columns: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.df)

    def kind(self, column: str) -> str:
        p = self.profile.column(column)
        return p.kind if p else "unknown"

    def col(self, column: str) -> ColumnProfile | None:
        return self.profile.column(column)

    def feature_columns(self) -> list[str]:
        """Columns other than the target and id columns."""
        return [c for c in self.df.columns if c != self.target and c not in self.id_columns]

    def sample(self, n: int | None = None) -> pd.DataFrame:
        limit = n or self.config.thresholds.max_rows_expensive
        if len(self.df) > limit:
            return self.df.sample(limit, random_state=0)
        return self.df


@dataclass
class DatasetContext:
    """Context for detectors that compare splits of one dataset."""

    dataset: TabularDataset
    profiles: dict[str, SplitProfile]
    target: str | None
    config: Config
    id_columns: list[str] = field(default_factory=list)


@dataclass
class ImageRecord:
    path: str
    split: str
    label: str | None
    bytes: int
    md5: str | None = None
    readable: bool = False
    error: str | None = None
    format: str | None = None
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    dhash: str | None = None
    brightness_mean: float | None = None
    brightness_std: float | None = None


@dataclass
class ImageContext:
    dataset: ImageDataset
    records: list[ImageRecord]
    config: Config


@dataclass
class FilesContext:
    """The data files of a folder or zip archive."""

    dataset: TabularDataset | ImageDataset | FileDataset
    files: list[FileEntry]
    config: Config
    #: The folder the relative paths in ``files`` start from; None for a zip read in place or files that
    #: cannot be opened.
    root: Path | None = None
    #: Opens files by relative path (from ``root`` or straight from a zip); None when they cannot be opened.
    store: FileStore | None = None

    def __post_init__(self) -> None:
        if self.store is None and self.root is not None:
            from ..io.store import FileStore

            self.store = FileStore(self.root)


class Detector(ABC):
    """Base class for all checks."""

    name: ClassVar[str]
    description: ClassVar[str] = ""
    #: "split" runs once per split, "dataset" once across splits, "image" on image datasets,
    #: "files" on the file names and sizes of any dataset with several files.
    scope: ClassVar[str] = "split"

    def skip_reason(self, ctx: Any) -> str | None:
        """Return a reason to skip this detector, or None to run it."""
        return None

    @abstractmethod
    def run(self, ctx: Any) -> list[Issue]:  # pragma: no cover - abstract
        ...

    def issue(
        self,
        code: str,
        title: str,
        *,
        severity: Severity,
        category: Category,
        description: str,
        why: str = "",
        suggestion: str = "",
        fix_code: str | None = None,
        confidence: Confidence = Confidence.CONFIRMED,
        columns: list[str] | None = None,
        affected_rows: int | None = None,
        affected_fraction: float | None = None,
        examples: list[Any] | None = None,
        example_rows: Any = None,
        details: dict[str, Any] | None = None,
        split: str | None = None,
    ) -> Issue:
        """Build an issue. Pass row labels (DataFrame index values) as ``example_rows``
        so reports can also show where those rows are in the source file."""
        if example_rows is not None:
            examples = list(example_rows)
        return Issue(
            code=code,
            detector=self.name,
            title=title,
            severity=severity,
            confidence=confidence,
            category=category,
            description=description,
            why_it_matters=why,
            suggestion=suggestion,
            fix_code=fix_code,
            columns=columns or [],
            affected_rows=affected_rows,
            affected_fraction=affected_fraction,
            examples=examples or [],
            examples_are_rows=example_rows is not None,
            details=details or {},
            split=split,
        )


_REGISTRY: dict[str, type[Detector]] = {}
_PLUGINS_LOADED = False


def register(cls: type[Detector]) -> type[Detector]:
    """Class decorator that makes a detector available to the inspector."""
    if not getattr(cls, "name", None):
        raise ValueError(f"{cls.__name__} must define a 'name'")
    _REGISTRY[cls.name] = cls
    return cls


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def _load_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    try:
        eps = entry_points(group="datasentry.detectors")
    except TypeError:  # pragma: no cover - Python < 3.10 API
        eps = entry_points().get("datasentry.detectors", [])  # type: ignore[attr-defined]
    for ep in eps:
        try:
            obj = ep.load()
            if isinstance(obj, type) and issubclass(obj, Detector):
                register(obj)
        except Exception:  # noqa: BLE001 - a broken plugin must not break inspection
            continue


def all_detectors() -> dict[str, type[Detector]]:
    _load_plugins()
    return dict(_REGISTRY)


def get_detectors(scope: str, disabled: list[str] | None = None) -> list[Detector]:
    disabled = set(disabled or [])
    return [cls() for name, cls in all_detectors().items() if cls.scope == scope and name not in disabled]
