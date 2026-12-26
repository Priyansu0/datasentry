"""Data models shared by the engine, reports, SDK and dashboard.

All models are Pydantic so they serialise cleanly to JSON and validate input
from config files and the dashboard API.
"""

from __future__ import annotations

import fnmatch
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ._utils import to_builtin


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "warning": 1, "critical": 2}[self.value]


class Confidence(str, Enum):
    """Whether a finding is a fact about the data or a pattern worth checking."""

    CONFIRMED = "confirmed"
    SUSPECTED = "suspected"


class Category(str, Enum):
    COMPLETENESS = "completeness"
    UNIQUENESS = "uniqueness"
    VALIDITY = "validity"
    CONSISTENCY = "consistency"
    BALANCE = "balance"
    LEAKAGE = "leakage"
    PRIVACY = "privacy"
    SECURITY = "security"


class Issue(BaseModel):
    """One problem found in a dataset, with an explanation and a suggested fix."""

    code: str = Field(description="Stable identifier, e.g. 'missing.high'.")
    detector: str
    title: str
    severity: Severity
    confidence: Confidence = Confidence.CONFIRMED
    category: Category
    description: str
    why_it_matters: str = ""
    suggestion: str = ""
    fix_code: str | None = None
    columns: list[str] = Field(default_factory=list)
    split: str | None = None
    affected_rows: int | None = None
    affected_fraction: float | None = None
    examples: list[Any] = Field(default_factory=list)
    examples_are_rows: bool = Field(
        default=False, description="True when the examples are row labels (the DataFrame index)."
    )
    example_locations: list[str | None] = Field(
        default_factory=list,
        description="Where each example row is in the source file, e.g. 'line 602 of test.csv'; "
        "empty when the data did not come from a file or the position cannot be determined.",
    )
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("examples", "details", mode="before")
    @classmethod
    def _jsonable(cls, value: Any) -> Any:
        return to_builtin(value)

    @property
    def unit(self) -> str:
        """What ``affected_fraction`` is a share of: rows, images or files."""
        family = self.code.split(".", 1)[0]
        return {"files": "files", "image": "images", "images": "images"}.get(family, "rows")

    def example_labels(self) -> list[str]:
        """Examples as shown to people: row labels read 'index 600 (line 602 of test.csv)'."""
        if not self.examples_are_rows:
            return [str(e) for e in self.examples]
        labels = []
        for i, example in enumerate(self.examples):
            where = self.example_locations[i] if i < len(self.example_locations) else None
            labels.append(f"index {example} ({where})" if where else f"index {example}")
        return labels

    @property
    def key(self) -> str:
        """Identity used to match the same issue across two reports."""
        return f"{self.code}|{self.split or ''}|{','.join(self.columns)}"

    def matches(self, pattern: str) -> bool:
        """Match ``code`` or ``code:column`` glob patterns, e.g. ``outliers.*``."""
        if ":" in pattern:
            code_pat, col_pat = pattern.split(":", 1)
            return fnmatch.fnmatch(self.code, code_pat) and any(
                fnmatch.fnmatch(c, col_pat) for c in self.columns
            )
        return fnmatch.fnmatch(self.code, pattern) or fnmatch.fnmatch(self.detector, pattern)


class NumericStats(BaseModel):
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    max: float | None = None
    skew: float | None = None
    zeros: int = 0
    negatives: int = 0


class TextStats(BaseModel):
    min_length: int | None = None
    mean_length: float | None = None
    max_length: int | None = None


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: str = Field(description="numeric, categorical, boolean, datetime, text, id or empty")
    count: int
    missing: int
    missing_fraction: float
    unique: int
    unique_fraction: float
    top_values: list[dict[str, Any]] = Field(default_factory=list)
    numeric: NumericStats | None = None
    text: TextStats | None = None
    histogram: dict[str, Any] | None = None

    @field_validator("top_values", "histogram", mode="before")
    @classmethod
    def _jsonable(cls, value: Any) -> Any:
        return to_builtin(value)


class SplitProfile(BaseModel):
    name: str
    rows: int
    columns: int
    memory_bytes: int
    missing_cells: int
    missing_fraction: float
    duplicate_rows: int
    column_profiles: list[ColumnProfile] = Field(default_factory=list)
    correlations: dict[str, Any] | None = None

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.column_profiles if c.name == name), None)


class ImageProfile(BaseModel):
    total_images: int
    readable_images: int
    total_bytes: int
    splits: dict[str, int] = Field(default_factory=dict)
    classes: dict[str, dict[str, int]] = Field(
        default_factory=dict, description="split -> class -> count"
    )
    formats: dict[str, int] = Field(default_factory=dict)
    modes: dict[str, int] = Field(default_factory=dict)
    width: NumericStats | None = None
    height: NumericStats | None = None
    size_samples: list[list[int]] = Field(default_factory=list)


class FileTypeStats(BaseModel):
    files: int
    bytes: int


class FilesProfile(BaseModel):
    """Sizes and types of the files in a folder or zip archive."""

    total_files: int
    total_bytes: int
    min_bytes: int
    median_bytes: int
    max_bytes: int
    types: dict[str, FileTypeStats] = Field(default_factory=dict, description="extension -> counts")

    def summary(self, max_types: int = 5) -> str:
        """'40 files, 9.2 MB · .bin 20, .json 18'."""
        from ._utils import human_bytes

        types = ", ".join(f"{ext} {t.files:,}" for ext, t in list(self.types.items())[:max_types])
        more = f" and {len(self.types) - max_types} more types" if len(self.types) > max_types else ""
        return f"{self.total_files:,} files, {human_bytes(self.total_bytes)} · {types}{more}"


class SkippedDetector(BaseModel):
    detector: str
    reason: str


class ScoreItem(BaseModel):
    issue_key: str
    title: str
    category: Category
    severity: Severity
    penalty: float


class GateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    score: float
    min_score: float | None = None

    def __bool__(self) -> bool:
        return self.passed


class Report(BaseModel):
    """The result of inspecting a dataset."""

    datasentry_version: str
    created_at: str
    name: str
    source: str
    kind: str = Field(description="tabular, image, files or torch")
    target: str | None = None
    target_inferred: bool = False
    splits: list[SplitProfile] = Field(default_factory=list)
    image_profile: ImageProfile | None = None
    files_profile: FilesProfile | None = Field(None, description="Set for folders and zips of several files.")
    issues: list[Issue] = Field(default_factory=list)
    ignored_issues: int = 0
    score: float = 100.0
    grade: str = "A"
    category_scores: dict[str, float] = Field(default_factory=dict)
    score_breakdown: list[ScoreItem] = Field(default_factory=list)
    detectors_run: list[str] = Field(default_factory=list)
    skipped_detectors: list[SkippedDetector] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    gate: dict[str, Any] | None = Field(None, description="Quality gate from the configuration in effect.")

    # -- convenience accessors -------------------------------------------------
    @property
    def critical(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == Severity.CRITICAL]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == Severity.WARNING]

    @property
    def info(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == Severity.INFO]

    @property
    def rows(self) -> int:
        if self.image_profile is not None:
            return self.image_profile.total_images
        if self.kind == "files" and self.files_profile is not None:
            return self.files_profile.total_files
        return sum(s.rows for s in self.splits)

    @property
    def n_columns(self) -> int:
        return max((s.columns for s in self.splits), default=0)

    @property
    def duplicate_rows_within_splits(self) -> int:
        """Rows repeated inside the same split (train against train, test against test)."""
        return sum(s.duplicate_rows for s in self.splits)

    @property
    def rows_shared_across_splits(self) -> int | None:
        """Rows of later splits that are exact copies of rows in an earlier split.

        None when the cross-split check did not run (a single split, or the check disabled),
        so a summary never shows 0 for something that was not checked.
        """
        if len(self.splits) < 2 or "split_leakage" not in self.detectors_run:
            return None
        return sum(i.affected_rows or 0 for i in self.issues if i.code == "leakage.split_overlap")

    def issues_for(
        self,
        *,
        column: str | None = None,
        severity: Severity | str | None = None,
        category: Category | str | None = None,
        code: str | None = None,
    ) -> list[Issue]:
        out = self.issues
        if column is not None:
            out = [i for i in out if column in i.columns]
        if severity is not None:
            out = [i for i in out if i.severity == Severity(severity)]
        if category is not None:
            out = [i for i in out if i.category == Category(category)]
        if code is not None:
            out = [i for i in out if i.matches(code)]
        return out

    # -- gates -------------------------------------------------------------------
    def evaluate_gate(self, gate: Any = None, **kwargs: Any) -> GateResult:
        """Evaluate a quality gate without raising. See :class:`GateConfig`."""
        from .core.gate import evaluate_gate

        return evaluate_gate(self, gate, **kwargs)

    def check(self, gate: Any = None, **kwargs: Any) -> Report:
        """Raise :class:`QualityGateError` if the report fails the gate.

        >>> datasentry.inspect("train.csv").check(min_score=80)
        """
        from .errors import QualityGateError

        result = self.evaluate_gate(gate, **kwargs)
        if not result.passed:
            raise QualityGateError(
                "Dataset failed the quality gate: " + "; ".join(result.reasons), result
            )
        return self

    def passes(self, gate: Any = None, **kwargs: Any) -> bool:
        return self.evaluate_gate(gate, **kwargs).passed

    # -- export ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        from .reports.json import write_json

        return write_json(self, path, indent=indent)

    def to_html(self, path: str | Path | None = None, *, offline: bool = False) -> str:
        from .reports.html import render_report

        return render_report(self, path, offline=offline)

    def to_markdown(self) -> str:
        from .reports.markdown import report_markdown

        return report_markdown(self)

    def summary(self) -> str:
        from .reports.text import report_text

        return report_text(self)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"<DataSentry Report {self.name!r}: score={self.score:.0f} ({self.grade}), "
            f"{len(self.critical)} critical, {len(self.warnings)} warnings, {len(self.info)} info>"
        )

    def _repr_html_(self) -> str:
        from .reports.html import report_notebook_html

        return report_notebook_html(self)


class ColumnDrift(BaseModel):
    column: str
    kind: str
    drift: str = Field(description="none, moderate or significant")
    psi: float | None = None
    ks_statistic: float | None = None
    ks_pvalue: float | None = None
    missing_old: float = 0.0
    missing_new: float = 0.0
    mean_old: float | None = None
    mean_new: float | None = None
    new_categories: list[str] = Field(default_factory=list)
    removed_categories: list[str] = Field(default_factory=list)
    old_distribution: dict[str, Any] | None = None
    new_distribution: dict[str, Any] | None = None

    @field_validator("old_distribution", "new_distribution", mode="before")
    @classmethod
    def _jsonable(cls, value: Any) -> Any:
        return to_builtin(value)


class Change(BaseModel):
    severity: Severity
    title: str
    description: str


class ComparisonReport(BaseModel):
    """The result of comparing two versions of a dataset."""

    datasentry_version: str
    created_at: str
    kind: str
    old_name: str
    new_name: str
    old_source: str
    new_source: str
    target: str | None = None
    old_rows: int
    new_rows: int
    old_score: float
    new_score: float
    added_columns: list[str] = Field(default_factory=list)
    removed_columns: list[str] = Field(default_factory=list)
    type_changes: list[dict[str, str]] = Field(default_factory=list)
    column_drift: list[ColumnDrift] = Field(default_factory=list)
    label_distribution: dict[str, dict[str, int]] | None = None
    image_changes: dict[str, Any] | None = None
    changes: list[Change] = Field(default_factory=list)
    new_issues: list[Issue] = Field(default_factory=list)
    resolved_issues: list[Issue] = Field(default_factory=list)
    duration_seconds: float = 0.0

    @property
    def drifted_columns(self) -> list[ColumnDrift]:
        return [d for d in self.column_drift if d.drift != "none"]

    @property
    def score_delta(self) -> float:
        return round(self.new_score - self.old_score, 1)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        from .reports.json import write_json

        return write_json(self, path, indent=indent)

    def to_html(self, path: str | Path | None = None, *, offline: bool = False) -> str:
        from .reports.html import render_comparison

        return render_comparison(self, path, offline=offline)

    def to_markdown(self) -> str:
        from .reports.markdown import comparison_markdown

        return comparison_markdown(self)

    def summary(self) -> str:
        from .reports.text import comparison_text

        return comparison_text(self)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"<DataSentry Comparison {self.old_name!r} -> {self.new_name!r}: "
            f"score {self.old_score:.0f} -> {self.new_score:.0f}, "
            f"{len(self.drifted_columns)} drifted columns>"
        )
