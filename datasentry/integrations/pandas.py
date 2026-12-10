"""pandas integration: ``df.datasentry.inspect()``.

Importing :mod:`datasentry` registers a ``datasentry`` accessor on every
DataFrame::

    report = df.datasentry.inspect(target="label")
    df.datasentry.check(min_score=80)          # raises QualityGateError on failure
    clean = df.datasentry.profile()
"""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd


class DataSentryAccessor:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def inspect(self, target: str | None = None, **kwargs: Any):  # noqa: ANN201
        from ..core.inspector import inspect

        return inspect(self._df, target=target, **kwargs)

    def check(self, target: str | None = None, *, gate: Any = None, **gate_options: Any):  # noqa: ANN201
        """Inspect and raise :class:`~datasentry.QualityGateError` if the gate fails."""
        return self.inspect(target=target).check(gate, **gate_options)

    def profile(self):  # noqa: ANN201
        from ..core.profiler import profile_split

        return profile_split(self._df, "data")

    def compare(self, other: pd.DataFrame, **kwargs: Any):  # noqa: ANN201
        from ..comparison import compare

        return compare(self._df, other, **kwargs)


with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # re-registering on reload is harmless
    pd.api.extensions.register_dataframe_accessor("datasentry")(DataSentryAccessor)
