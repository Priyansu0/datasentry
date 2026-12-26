"""Configuration: thresholds, ignore rules and quality gates.

Configuration is read, in order of precedence, from:

1. arguments passed to ``inspect()`` or the CLI,
2. a file passed with ``--config``,
3. ``datasentry.toml`` in the dataset folder or the current directory,
4. ``[tool.datasentry]`` in ``pyproject.toml`` in the current directory.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ConfigError
from .models import Severity

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missing_warning: float = Field(0.05, ge=0, le=1, description="Missing fraction that triggers a warning.")
    missing_critical: float = Field(0.40, ge=0, le=1, description="Missing fraction that is critical.")
    duplicate_warning: float = Field(0.0, ge=0, le=1, description="Duplicate-row fraction above which a warning is raised.")
    duplicate_critical: float = Field(0.10, ge=0, le=1)
    outlier_iqr_k: float = Field(3.0, gt=0, description="IQR multiplier for extreme outliers.")
    outlier_warning: float = Field(0.01, ge=0, le=1, description="Outlier fraction above which a warning is raised.")
    imbalance_warning: float = Field(3.0, ge=1, description="Majority/minority ratio for a warning.")
    imbalance_critical: float = Field(20.0, ge=1, description="Majority/minority ratio that is critical.")
    min_class_samples: int = Field(10, ge=1, description="Classes with fewer samples are flagged.")
    leakage_purity: float = Field(0.98, gt=0, le=1, description="Single-feature purity that suggests leakage.")
    correlation: float = Field(0.98, gt=0, le=1, description="|r| above which two features are redundant.")
    near_constant: float = Field(0.99, gt=0, le=1)
    drift_psi_moderate: float = Field(0.10, ge=0)
    drift_psi_significant: float = Field(0.25, ge=0)
    min_image_side: int = Field(32, ge=1)
    file_size_ratio: float | None = Field(
        None, gt=1, description="Flag files more than this many times smaller or larger than is typical for their "
        "folder, e.g. 1.1 for (almost) equal sizes. Unset: only clear outliers are flagged.")
    max_rows_expensive: int = Field(200_000, ge=1000, description="Rows sampled for expensive checks.")


class GateConfig(BaseModel):
    """Rules a dataset must satisfy to pass ``datasentry check`` or ``report.check()``."""

    model_config = ConfigDict(extra="forbid")

    min_score: float | None = Field(None, ge=0, le=100)
    fail_on: list[Severity] = Field(default_factory=lambda: [Severity.CRITICAL])
    include_suspected: bool = Field(True, description="Count suspected findings when applying fail_on.")
    max_warnings: int | None = Field(None, ge=0)
    max_missing_fraction: float | None = Field(None, ge=0, le=1)
    forbid: list[str] = Field(default_factory=list, description="Issue codes that always fail, globs allowed.")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str | None = None
    ignore_columns: list[str] = Field(default_factory=list)
    id_columns: list[str] = Field(default_factory=list)
    disable: list[str] = Field(default_factory=list, description="Detector names to skip.")
    ignore: list[str] = Field(default_factory=list, description="Issue codes to drop, e.g. 'outliers.*' or 'missing.high:notes'.")
    sample_rows: int | None = Field(None, ge=1, description="Only read the first N rows of each file.")
    thresholds: Thresholds = Field(default_factory=Thresholds)
    gate: GateConfig = Field(default_factory=GateConfig)
    redact: bool = Field(True, description="Mask personal data (emails, card numbers, ...) in reports.")
    baseline: Any = Field(
        None, description="A baseline (path to a JSON file, or a Baseline object) to check the data against."
    )

    def merged(self, **overrides: Any) -> Config:
        """Return a copy with non-None overrides applied."""
        data = self.model_dump()
        for key, value in overrides.items():
            if value is None:
                continue
            if key in ("thresholds", "gate") and isinstance(value, dict):
                data[key].update(value)
            else:
                data[key] = value
        try:
            return Config.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(f"Invalid configuration: {exc}") from exc


CONFIG_FILENAMES = ("datasentry.toml", ".datasentry.toml")


def load_config_file(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Could not parse {path}: {exc}") from exc
    if path.name == "pyproject.toml":
        data = data.get("tool", {}).get("datasentry", {})
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc


def find_config(*search_dirs: str | Path | None) -> Path | None:
    """Locate a config file near the dataset or in the working directory."""
    dirs: list[Path] = []
    for d in search_dirs:
        if d is None:
            continue
        d = Path(d)
        dirs.append(d if d.is_dir() else d.parent)
    dirs.append(Path.cwd())
    for d in dirs:
        for name in CONFIG_FILENAMES:
            candidate = d / name
            if candidate.is_file():
                return candidate
    pyproject = Path.cwd() / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            return None
        if "datasentry" in data.get("tool", {}):
            return pyproject
    return None


def resolve_config(
    config: Config | dict | str | Path | None = None, source: Any = None
) -> Config:
    """Turn whatever the user passed into a :class:`Config`."""
    if isinstance(config, Config):
        return config
    if isinstance(config, dict):
        try:
            return Config.model_validate(config)
        except ValidationError as exc:
            raise ConfigError(f"Invalid configuration: {exc}") from exc
    if isinstance(config, (str, Path)):
        return load_config_file(config)
    search = Path(source) if isinstance(source, (str, Path)) else None
    found = find_config(search)
    return load_config_file(found) if found else Config()


EXAMPLE_CONFIG = '''# DataSentry configuration — https://github.com/Priyansu0/datasentry/blob/main/docs/configuration.md

# Column the model predicts. Inferred from names like "target" or "label" when omitted.
# target = "label"

# Columns to leave out of every check.
ignore_columns = []

# Columns that identify an entity (customer, patient, ...). Used for entity-leakage checks.
id_columns = []

# Detectors to switch off. Run `datasentry detectors` to list them.
disable = []

# Findings to drop from the report. Globs allowed; "code:column" targets one column.
# ignore = ["outliers.*", "missing.high:notes"]
ignore = []

[thresholds]
missing_warning = 0.05
missing_critical = 0.40
duplicate_critical = 0.10
outlier_iqr_k = 3.0
imbalance_warning = 3.0
imbalance_critical = 20.0
min_class_samples = 10
leakage_purity = 0.98
correlation = 0.98
# file_size_ratio = 1.1   # files in a folder must be within 1.1x of the typical size

[gate]
# Used by `datasentry check` and report.check()
min_score = 70
fail_on = ["critical"]
include_suspected = true
# max_warnings = 10
# max_missing_fraction = 0.2
# forbid = ["leakage.*"]
'''
