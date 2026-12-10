"""DataSentry — find quality problems, leakage and drift in ML datasets.

Quick start::

    import datasentry

    report = datasentry.inspect("./data", target="label")
    print(report.score, report.grade)
    for issue in report.issues:
        print(issue.severity, issue.title)
    report.to_html("report.html")

Everything runs locally; no data leaves your machine.
"""

from __future__ import annotations

__version__ = "1.0.0"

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


def compare(old, new, **kwargs) -> ComparisonReport:  # noqa: ANN001
    """Compare two versions of a dataset. See :func:`datasentry.comparison.compare`."""
    from .comparison import compare as _compare

    return _compare(old, new, **kwargs)


__all__ = [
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
    "inspect",
    "load",
    "profile",
    "register",
]
