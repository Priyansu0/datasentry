"""Built-in detectors. Importing this package registers them."""

from . import (  # noqa: F401
    duplicates,
    files,
    images,
    imbalance,
    label_errors,
    leakage,
    missing_values,
    outliers,
    privacy,
    secrets,
    splits,
    structure,
    text,
    types,
)
from .base import (
    DatasetContext,
    Detector,
    FilesContext,
    ImageContext,
    ImageRecord,
    SplitContext,
    all_detectors,
    get_detectors,
    register,
    unregister,
)

__all__ = [
    "DatasetContext",
    "Detector",
    "FilesContext",
    "ImageContext",
    "ImageRecord",
    "SplitContext",
    "all_detectors",
    "get_detectors",
    "register",
    "unregister",
]
