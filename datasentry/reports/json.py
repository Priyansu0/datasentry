"""JSON reports — the machine-readable form of every report."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

SCHEMA_VERSION = "1"


def to_json(model: BaseModel, indent: int = 2) -> str:
    data = model.model_dump(mode="json")
    data = {"schema_version": SCHEMA_VERSION, **data}
    return json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False, default=str)


def write_json(model: BaseModel, path: str | Path | None = None, indent: int = 2) -> str:
    text = to_json(model, indent=indent)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return text


def load_report(path: str | Path):  # noqa: ANN201
    """Load a JSON report written by DataSentry back into a model."""
    from ..models import ComparisonReport, Report

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop("schema_version", None)
    if "old_score" in data:
        return ComparisonReport.model_validate(data)
    return Report.model_validate(data)
