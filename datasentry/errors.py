"""Exceptions raised by DataSentry.

Every exception derives from :class:`DataSentryError` so callers can catch
DataSentry failures without swallowing unrelated errors.
"""

from __future__ import annotations


class DataSentryError(Exception):
    """Base class for all DataSentry errors."""

    hint: str | None = None

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        if hint is not None:
            self.hint = hint


class DatasetNotFoundError(DataSentryError):
    """The path given to DataSentry does not exist."""


class UnsupportedFormatError(DataSentryError):
    """The file or folder is not in a format DataSentry can read."""


class DatasetLoadError(DataSentryError):
    """The dataset exists and looks supported, but could not be parsed."""


class ConfigError(DataSentryError):
    """The configuration file or options are invalid."""


class QualityGateError(DataSentryError):
    """A dataset failed a quality gate. ``result`` holds the details."""

    def __init__(self, message: str, result=None) -> None:  # noqa: ANN001
        super().__init__(message)
        self.result = result
