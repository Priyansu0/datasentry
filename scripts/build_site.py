"""Build the website: the documentation plus the in-browser app.

    python scripts/build_site.py            # writes ./site
    python -m http.server -d site 8000      # preview at http://localhost:8000/app/

The app (docs/app) runs DataSentry with Pyodide, Python compiled to
WebAssembly. Everything it needs is served from the site itself, so the app
works on any network that can reach the site and depends on no third-party CDN:

* site/app/pyodide/  the Pyodide runtime and the packages the app loads,
  taken from the official Pyodide release and checked against the SHA-256
  hashes in Pyodide's lock file;
* site/app/*.whl     DataSentry plus the pure-Python wheels Pyodide does not
  ship (openpyxl, and plotly, which the app loads only for full reports);
* site/app/wheel.json  the file names, read by the app.

Set PYODIDE_DIST to an unpacked Pyodide release folder to skip the download.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"

PYODIDE_VERSION = "314.0.8"
PYODIDE_URL = f"https://github.com/pyodide/pyodide/releases/download/{PYODIDE_VERSION}/pyodide-{PYODIDE_VERSION}.tar.bz2"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "datasentry-site"
CORE_FILES = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
# Loaded at start-up, and on demand (pyarrow only when a Parquet file is added).
PACKAGES = ["pandas", "numpy", "pydantic", "jinja2", "micropip", "narwhals", "packaging"]
ON_DEMAND = ["pyarrow", "pillow"]  # pillow: when a zip (which may hold images) is scanned

EXTRA_WHEELS = ["openpyxl>=3.1,<4", "et-xmlfile"]
LAZY_WHEELS = {"plotly": "plotly>=5,<8"}


def pyodide_source() -> Path:
    """An unpacked Pyodide release: PYODIDE_DIST, or downloaded once into the cache."""
    if os.environ.get("PYODIDE_DIST"):
        return Path(os.environ["PYODIDE_DIST"])
    target = CACHE / f"pyodide-{PYODIDE_VERSION}"
    if not (target / "pyodide-lock.json").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        archive = CACHE / f"pyodide-{PYODIDE_VERSION}.tar.bz2"
        if not archive.exists():
            print(f"Downloading {PYODIDE_URL}")
            urllib.request.urlretrieve(PYODIDE_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
        (CACHE / "pyodide").rename(target)
        archive.unlink()
    return target


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


def closure(lock: dict, names: list[str]) -> set[str]:
    """Lock-file keys of ``names`` and everything they depend on."""
    keys = {_norm(k): k for k in lock["packages"]}
    seen: set[str] = set()
    todo = [keys[_norm(n)] for n in names]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        todo.extend(keys[_norm(d)] for d in lock["packages"][key]["depends"])
    return seen


def copy_pyodide(dest: Path) -> int:
    """Copy the runtime and packages; return the bytes the app downloads at start-up."""
    src = pyodide_source()
    dest.mkdir(parents=True, exist_ok=True)
    startup = 0
    for name in CORE_FILES:
        shutil.copy(src / name, dest / name)
        startup += (dest / name).stat().st_size
    lock = json.loads((src / "pyodide-lock.json").read_text())
    at_start = closure(lock, PACKAGES)
    for name in sorted(closure(lock, PACKAGES + ON_DEMAND)):
        pkg = lock["packages"][name]
        data = (src / pkg["file_name"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != pkg["sha256"]:
            raise SystemExit(f"Checksum mismatch for {pkg['file_name']}")
        (dest / pkg["file_name"]).write_bytes(data)
        if name in at_start:
            startup += len(data)
    return startup


def main() -> None:
    subprocess.run([sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(SITE)], cwd=ROOT, check=True)
    app = SITE / "app"
    for old in app.glob("*.whl"):
        old.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", tmp], cwd=ROOT, check=True)
        pip = [sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary", ":all:", "--dest"]
        subprocess.run([*pip, tmp, *EXTRA_WHEELS], check=True)
        lazy_dir = Path(tmp) / "lazy"
        subprocess.run([*pip, str(lazy_dir), *LAZY_WHEELS.values()], check=True)
        wheels = sorted(Path(tmp).glob("*.whl"))
        lazy = {name: next(lazy_dir.glob(f"{name}-*.whl")) for name in LAZY_WHEELS}
        for wheel in [*wheels, *lazy.values()]:
            shutil.copy(wheel, app / wheel.name)
    main_wheel = next(w.name for w in wheels if w.name.startswith("datasentry-"))
    startup = copy_pyodide(app / "pyodide") + sum(w.stat().st_size for w in app.glob("*.whl") if w.name in {x.name for x in wheels})
    manifest = {
        "file": main_wheel,
        "deps": [w.name for w in wheels if w.name != main_wheel],
        "lazy": {name: path.name for name, path in lazy.items()},
        "pyodide": PYODIDE_VERSION,
        # Shown as download progress; the browser counts decoded bytes, so these are file sizes.
        "startup_bytes": startup,
    }
    (app / "wheel.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"Site written to {SITE}: {main_wheel}, Pyodide {PYODIDE_VERSION} ({startup / 1e6:.1f} MB at start-up)")


if __name__ == "__main__":
    main()
