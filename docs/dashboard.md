# Dashboard

```bash
pip install "datasentry[dashboard] @ git+https://github.com/Priyansu0/datasentry"
datasentry dashboard                          # http://127.0.0.1:8765
datasentry dashboard ./data ./images          # pre-inspect these on startup
DATASENTRY_CACHE_DIR=~/.datasentry datasentry dashboard   # keep history between restarts
```

The dashboard is a FastAPI app with a single-page UI. You can:

- inspect a dataset by path (with a folder browser), with an optional target and row sample;
- compare two versions;
- browse the history of runs, then open full reports or download JSON.

## Security

The dashboard reads files on the machine where it runs, with your user's permissions. It binds to `127.0.0.1` by default. Binding to `0.0.0.0` exposes your files to your network, and prints a warning.

## API

Interactive API docs are at `/api/docs`.

| Endpoint | Description |
|---|---|
| `POST /api/inspect` `{path, target?, sample_rows?, ignore?}` | Run an inspection |
| `POST /api/compare` `{old, new, target?}` | Run a comparison |
| `GET /api/runs` | History |
| `GET /api/runs/{id}` | A run's full JSON |
| `GET /api/runs/{id}/report.html` | The HTML report |
| `GET /api/runs/{id}/report.json` | Download JSON |
| `DELETE /api/runs/{id}` | Remove from history |
| `GET /api/browse?path=` | List a folder |

## Why not React (yet)?

The roadmap prioritised a reliable engine over a heavy frontend. The UI is a single dependency-free HTML file shipped inside the package, so it needs no Node toolchain or build step. A richer React + TypeScript UI is on the roadmap, and the JSON API above is already the contract it will use.
