"""Built-in detectors. Importing this package registers them."""

from . import (  # noqa: F401
    duplicates,
    images,
    imbalance,
    leakage,
    missing_values,
    outliers,
    splits,
    structure,
    types,
)
from .base import (
    DatasetContext,
    Detector,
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
    "ImageContext",
    "ImageRecord",
    "SplitContext",
    "all_detectors",
    "get_detectors",
    "register",
    "unregister",
]
