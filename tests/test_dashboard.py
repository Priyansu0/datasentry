from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from datasentry.dashboard.app import create_app  # noqa: E402


@pytest.fixture
def csv(tmp_path: Path, messy_df: pd.DataFrame) -> Path:
    p = tmp_path / "data" / "messy.csv"
    p.parent.mkdir()
    messy_df.to_csv(p, index=False)
    return p


def test_dashboard_flow(csv: Path, tmp_path: Path) -> None:
    client = TestClient(create_app(cache_dir=tmp_path / "cache"))
    assert "DataSentry" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"

    res = client.post("/api/inspect", json={"path": str(csv), "target": "target"})
    assert res.status_code == 200
    rid = res.json()["id"]
    assert res.json()["summary"]["critical"] >= 1

    runs = client.get("/api/runs").json()
    assert runs[0]["id"] == rid
    assert client.get(f"/api/runs/{rid}").json()["type"] == "inspection"
    assert "<!DOCTYPE html>" in client.get(f"/api/runs/{rid}/report.html").text
    assert client.get(f"/api/runs/{rid}/report.json").json()["score"] == runs[0]["score"]

    cmp = client.post("/api/compare", json={"old": str(csv), "new": str(csv)})
    assert cmp.status_code == 200
    cid = cmp.json()["id"]
    assert client.get(f"/api/runs/{cid}").json()["type"] == "comparison"
    assert "comparison" in client.get(f"/api/runs/{cid}/report.html").text.lower()

    # Persistence: a new app with the same cache dir sees both runs
    again = TestClient(create_app(cache_dir=tmp_path / "cache"))
    assert {r["id"] for r in again.get("/api/runs").json()} == {rid, cid}

    assert client.delete(f"/api/runs/{rid}").json()["deleted"]
    assert client.delete(f"/api/runs/{rid}").status_code == 404
    for url in (f"/api/runs/{rid}", f"/api/runs/{rid}/report.html", f"/api/runs/{rid}/report.json"):
        assert client.get(url).status_code == 404


def test_dashboard_errors_and_browse(csv: Path) -> None:
    client = TestClient(create_app(preload=[str(csv), "/does/not/exist"]))
    assert len(client.get("/api/runs").json()) == 1
    bad = client.post("/api/inspect", json={"path": "/does/not/exist"})
    assert bad.status_code == 400 and "not found" in bad.json()["detail"]["error"].lower()
    assert client.post("/api/compare", json={"old": "/nope", "new": "/nope"}).status_code == 400
    listing = client.get("/api/browse", params={"path": str(csv.parent)}).json()
    assert any(e["name"] == "messy.csv" and e["kind"] == "data" for e in listing["entries"])
    assert client.get("/api/browse", params={"path": str(csv)}).json()["path"] == str(csv.parent.resolve())
    assert client.get("/api/browse", params={"path": "/does/not/exist"}).status_code == 404
    assert client.get("/api/browse").status_code == 200
