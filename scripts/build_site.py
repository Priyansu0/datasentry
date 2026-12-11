"""Build the website: the documentation plus the in-browser app.

    python scripts/build_site.py            # writes ./site
    python -m http.server -d site 8000      # preview at http://localhost:8000/app/

The app (docs/app) runs DataSentry with Pyodide, so it needs the package as a
wheel next to it. This script builds the docs with MkDocs, builds the wheel and
downloads the pure-Python wheels the app needs that Pyodide does not ship
(plotly, openpyxl), so the app loads everything from the same site. wheel.json
tells the app the file names.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
# Pure-Python wheels the app installs itself; Pyodide provides everything else.
EXTRA_WHEELS = ["plotly>=5,<8", "openpyxl>=3.1,<4", "et-xmlfile"]


def main() -> None:
    subprocess.run([sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(SITE)], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", tmp], cwd=ROOT, check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary", ":all:",
             "--dest", tmp, *EXTRA_WHEELS],
            check=True,
        )
        wheels = sorted(Path(tmp).glob("*.whl"))
        app = SITE / "app"
        for old in app.glob("*.whl"):
            old.unlink()
        for wheel in wheels:
            shutil.copy(wheel, app / wheel.name)
    main_wheel = next(w.name for w in wheels if w.name.startswith("datasentry-"))
    deps = [w.name for w in wheels if w.name != main_wheel]
    (app / "wheel.json").write_text(json.dumps({"file": main_wheel, "deps": deps}) + "\n", encoding="utf-8")
    print(f"Site written to {SITE} (app uses {main_wheel} + {', '.join(deps)})")


if __name__ == "__main__":
    main()
