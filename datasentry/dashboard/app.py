"""Local web dashboard (FastAPI).

The dashboard reads datasets from the machine it runs on and binds to
127.0.0.1 by default. Inspection results are kept in memory and, if a cache
directory is configured, saved as JSON so they survive restarts.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..comparison import compare
from ..core.inspector import inspect
from ..errors import DataSentryError
from ..io.loader import IMAGE_EXTENSIONS, TABULAR_EXTENSIONS
from ..models import ComparisonReport, Report
from ..reports.json import load_report

STATIC = Path(__file__).parent / "static"


class InspectRequest(BaseModel):
    path: str
    target: str | None = None
    sample_rows: int | None = Field(None, ge=1)
    ignore: list[str] = Field(default_factory=list)


class CompareRequest(BaseModel):
    old: str
    new: str
    target: str | None = None


class Store:
    """Thread-safe in-memory store with optional JSON persistence."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.lock = threading.Lock()
        self.reports: dict[str, Report] = {}
        self.comparisons: dict[str, ComparisonReport] = {}
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for f in sorted(cache_dir.glob("*.json")):
                try:
                    obj = load_report(f)
                except Exception:  # noqa: BLE001 - skip unreadable cache entries
                    continue
                target = self.comparisons if isinstance(obj, ComparisonReport) else self.reports
                target[f.stem] = obj  # type: ignore[assignment]

    def add(self, obj: Report | ComparisonReport) -> str:
        rid = uuid.uuid4().hex[:10]
        with self.lock:
            if isinstance(obj, ComparisonReport):
                self.comparisons[rid] = obj
            else:
                self.reports[rid] = obj
        if self.cache_dir:
            obj.to_json(self.cache_dir / f"{rid}.json")
        return rid

    def delete(self, rid: str) -> bool:
        with self.lock:
            found = self.reports.pop(rid, None) or self.comparisons.pop(rid, None)
        if self.cache_dir and (self.cache_dir / f"{rid}.json").exists():
            (self.cache_dir / f"{rid}.json").unlink()
        return found is not None


def _summary(rid: str, r: Report) -> dict[str, Any]:
    return {
        "id": rid, "type": "inspection", "name": r.name, "source": r.source, "kind": r.kind,
        "score": r.score, "grade": r.grade, "created_at": r.created_at, "rows": r.rows,
        "critical": len(r.critical), "warnings": len(r.warnings), "info": len(r.info),
    }


def _cmp_summary(rid: str, c: ComparisonReport) -> dict[str, Any]:
    return {
        "id": rid, "type": "comparison", "name": f"{c.old_name} → {c.new_name}", "kind": c.kind,
        "old_score": c.old_score, "new_score": c.new_score, "created_at": c.created_at,
        "drifted": len(c.drifted_columns), "changes": len(c.changes),
    }


def _error(exc: Exception) -> HTTPException:
    detail = str(exc)
    hint = getattr(exc, "hint", None)
    return HTTPException(status_code=400, detail={"error": detail, "hint": hint})


def create_app(preload: list[str] | None = None, cache_dir: str | Path | None = None) -> FastAPI:
    cache = cache_dir or os.environ.get("DATASENTRY_CACHE_DIR")
    store = Store(Path(cache).expanduser() if cache else None)
    app = FastAPI(title="DataSentry", version=__version__, docs_url="/api/docs", redoc_url=None)
    app.state.store = store

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        items = [_summary(k, v) for k, v in store.reports.items()]
        items += [_cmp_summary(k, v) for k, v in store.comparisons.items()]
        return sorted(items, key=lambda x: x["created_at"], reverse=True)

    @app.post("/api/inspect")
    def run_inspect(req: InspectRequest) -> dict[str, Any]:
        try:
            report = inspect(req.path, target=req.target or None, sample_rows=req.sample_rows,
                             ignore=req.ignore or None)
        except (DataSentryError, OSError) as exc:
            raise _error(exc) from exc
        rid = store.add(report)
        return {"id": rid, "summary": _summary(rid, report), "report": report.to_dict()}

    @app.post("/api/compare")
    def run_compare(req: CompareRequest) -> dict[str, Any]:
        try:
            cmp = compare(req.old, req.new, target=req.target or None)
        except (DataSentryError, OSError) as exc:
            raise _error(exc) from exc
        rid = store.add(cmp)
        return {"id": rid, "summary": _cmp_summary(rid, cmp), "comparison": cmp.to_dict()}

    @app.get("/api/runs/{rid}")
    def get_run(rid: str) -> dict[str, Any]:
        if rid in store.reports:
            return {"type": "inspection", "report": store.reports[rid].to_dict()}
        if rid in store.comparisons:
            return {"type": "comparison", "comparison": store.comparisons[rid].to_dict()}
        raise HTTPException(status_code=404, detail="Run not found")

    @app.delete("/api/runs/{rid}")
    def delete_run(rid: str) -> dict[str, bool]:
        if not store.delete(rid):
            raise HTTPException(status_code=404, detail="Run not found")
        return {"deleted": True}

    @app.get("/api/runs/{rid}/report.html", response_class=HTMLResponse)
    def run_html(rid: str) -> HTMLResponse:
        if rid in store.reports:
            return HTMLResponse(store.reports[rid].to_html())
        if rid in store.comparisons:
            return HTMLResponse(store.comparisons[rid].to_html())
        raise HTTPException(status_code=404, detail="Run not found")

    @app.get("/api/runs/{rid}/report.json")
    def run_json(rid: str) -> HTMLResponse:
        obj = store.reports.get(rid) or store.comparisons.get(rid)
        if obj is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return HTMLResponse(obj.to_json(), media_type="application/json",
                            headers={"Content-Disposition": f'attachment; filename="datasentry-{rid}.json"'})

    @app.get("/api/browse")
    def browse(path: str | None = None) -> dict[str, Any]:
        """List a local folder so the UI can offer a path picker."""
        base = Path(path).expanduser() if path else Path.cwd()
        if not base.exists():
            raise HTTPException(status_code=404, detail=f"Not found: {base}")
        if base.is_file():
            base = base.parent
        entries = []
        try:
            for p in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:500]:
                if p.name.startswith("."):
                    continue
                suffix = p.suffix.lower()
                kind = "dir" if p.is_dir() else ("data" if suffix in TABULAR_EXTENSIONS else
                                                  "image" if suffix in IMAGE_EXTENSIONS else "other")
                if kind in ("dir", "data"):
                    entries.append({"name": p.name, "path": str(p), "kind": kind})
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"path": str(base.resolve()), "parent": str(base.resolve().parent), "entries": entries}

    for p in preload or []:
        try:
            store.add(inspect(p))
        except DataSentryError as exc:
            print(json.dumps({"preload_failed": p, "error": str(exc)}))  # noqa: T201
    return app
