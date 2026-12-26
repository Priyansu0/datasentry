"""DataSentry — find quality problems, leakage and drift in ML datasets.

Quick start::

    import datasentry

    report = datasentry.inspect("./data", target="label")
    print(report.score, report.grade)
    for issue in report.issues:
        print(issue.severity, issue.title)
    report.to_html("report.html")

    cleaned = datasentry.fix("data.csv")          # safe fixes + a reproducible script
    datasentry.create_baseline("train.csv").save("baseline.json")
    datasentry.inspect("new_batch.csv", baseline="baseline.json")

Everything runs locally; no data leaves your machine.
"""

from __future__ import annotations

__version__ = "1.2.0"

from .baseline import Baseline, create_baseline  # noqa: E402
from .config import Config, GateConfig, Thresholds  # noqa: E402
from .core.inspector import inspect  # noqa: E402
from .core.profiler import profile  # noqa: E402
from .detectors import Detector, register  # noqa: E402
from .errors import (  # noqa: E402
    ConfigError,
    DataSentryError,
    DatasetLoadError,
    DatasetNotFoundError,
    QualityGateError,
    UnsupportedFormatError,
)
from .integrations import pandas as _pandas_accessor  # noqa: E402,F401  (registers df.datasentry)
from .io.loader import load  # noqa: E402
from .models import (  # noqa: E402
    Category,
    ComparisonReport,
    Confidence,
    GateResult,
    Issue,
    Report,
    Severity,
)


def fix(source, **kwargs):  # noqa: ANN001, ANN201
    """Apply safe fixes and return a :class:`~datasentry.fixer.FixResult`. See :func:`datasentry.fixer.fix`."""
    from .fixer import fix as _fix

    return _fix(source, **kwargs)


def rename(source, output=None, **kwargs):  # noqa: ANN001, ANN201
    """Copy a folder or zip with consistent file names. See :func:`datasentry.renamer.rename`."""
    from .renamer import rename as _rename

    return _rename(source, output, **kwargs)


def compare(old, new, **kwargs) -> ComparisonReport:  # noqa: ANN001
    """Compare two versions of a dataset. See :func:`datasentry.comparison.compare`."""
    from .comparison import compare as _compare

    return _compare(old, new, **kwargs)


__all__ = [
    "Baseline",
    "Category",
    "ComparisonReport",
    "Confidence",
    "Config",
    "ConfigError",
    "DataSentryError",
    "DatasetLoadError",
    "DatasetNotFoundError",
    "Detector",
    "GateConfig",
    "GateResult",
    "Issue",
    "QualityGateError",
    "Report",
    "Severity",
    "Thresholds",
    "UnsupportedFormatError",
    "__version__",
    "compare",
    "create_baseline",
    "fix",
    "inspect",
    "load",
    "profile",
    "register",
    "rename",
]
