"""Regenerate README assets: a terminal capture (SVG) of `datasentry inspect`.

    python examples/generate_datasets.py
    python scripts/make_assets.py

Browser screenshots of the HTML report and dashboard are taken manually
(or with any headless Chromium) and saved in docs/assets/.
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

import datasentry
from datasentry.cli.render import render_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data"
ASSETS = ROOT / "docs" / "assets"


def main() -> None:
    console = Console(record=True, width=96, force_terminal=True)
    console.print("[bold green]$[/bold green] datasentry inspect examples/data/loans --target defaulted\n")
    report = datasentry.inspect(DATA / "loans", target="defaulted")
    report.source = "examples/data/loans"  # keep local paths out of the image
    render_report(console, report)
    console.print("\n[bold]Report:[/bold] datasentry-report.html")
    ASSETS.mkdir(parents=True, exist_ok=True)
    console.save_svg(str(ASSETS / "terminal.svg"), title="datasentry inspect")
    print(f"wrote {ASSETS / 'terminal.svg'}")


if __name__ == "__main__":
    main()
