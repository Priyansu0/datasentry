"""The ``datasentry`` command-line interface."""

from __future__ import annotations

import contextlib
import os
import sys
import webbrowser
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from .. import __version__
from ..config import EXAMPLE_CONFIG, Config, resolve_config
from ..errors import DataSentryError
from ..models import Severity

app = typer.Typer(
    name="datasentry",
    help="Find quality problems, leakage and drift in ML datasets. Runs locally; your data never leaves this machine.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _tolerate_narrow_encodings() -> None:
    """Replace characters the terminal cannot encode instead of crashing.

    Windows pipes and legacy consoles often use cp1252, which has no glyph for
    symbols like ✖ or →.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            with contextlib.suppress(ValueError, OSError):  # detached or closed stream
                stream.reconfigure(errors="replace")


_tolerate_narrow_encodings()
console = Console()
err = Console(stderr=True)


class OutputFormat(str, Enum):
    text = "text"
    json = "json"
    markdown = "markdown"
    none = "none"


class ReportFormat(str, Enum):
    html = "html"
    json = "json"
    markdown = "markdown"


def _version(value: bool) -> None:
    if value:
        console.print(f"datasentry {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool | None, typer.Option("--version", "-V", callback=_version, is_eager=True,
                                                    help="Show the version and exit.")] = None,
) -> None:
    """DataSentry command-line interface."""


# ----------------------------------------------------------------------------- helpers
TargetOpt = Annotated[str | None, typer.Option("--target", "-t", help="Label column. Inferred from names like 'label' or 'target' if omitted.")]
ConfigOpt = Annotated[Path | None, typer.Option("--config", "-c", help="Path to a datasentry.toml file.", exists=True, dir_okay=False)]
SampleOpt = Annotated[int | None, typer.Option("--sample", help="Only read the first N rows of each file.", min=1)]
IgnoreOpt = Annotated[list[str] | None, typer.Option("--ignore", help="Issue code to ignore (glob, repeatable), e.g. 'outliers.*'.")]
DisableOpt = Annotated[list[str] | None, typer.Option("--disable", help="Detector to skip (repeatable).")]
BaselineOpt = Annotated[Path | None, typer.Option(
    "--baseline", "-b", help="Check the data against a baseline from 'datasentry baseline'.", exists=True, dir_okay=False)]


def _config(config: Path | None, path: str | Path | None, ignore: list[str] | None,
            disable: list[str] | None, baseline: Path | None = None) -> Config:
    cfg = resolve_config(config, path)
    if baseline:
        cfg = cfg.merged(baseline=str(baseline))
    if ignore:
        cfg = cfg.merged(ignore=cfg.ignore + ignore)
    if disable:
        cfg = cfg.merged(disable=cfg.disable + disable)
    return cfg


def _fail(exc: Exception) -> None:
    err.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
    hint = getattr(exc, "hint", None)
    if hint:
        err.print(f"[dim]{escape(hint)}[/dim]")
    if os.environ.get("DATASENTRY_DEBUG"):
        raise exc
    raise typer.Exit(code=2)


def _inspect(path: Path, target, cfg, sample):  # noqa: ANN001, ANN202
    from ..core.inspector import inspect

    with console.status(f"Inspecting [bold]{path}[/bold]…", spinner="dots") if sys.stdout.isatty() else _null():
        return inspect(path, target=target, config=cfg, sample_rows=sample)


class _null:
    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *a):  # noqa: ANN002, ANN204
        return False


def _emit(report, fmt: OutputFormat, verbose: bool) -> None:  # noqa: ANN001
    from .render import render_report

    if fmt == OutputFormat.text:
        render_report(console, report, verbose=verbose)
    elif fmt == OutputFormat.json:
        sys.stdout.write(report.to_json() + "\n")
    elif fmt == OutputFormat.markdown:
        sys.stdout.write(report.to_markdown())


def _next_steps(path: str, report) -> None:  # noqa: ANN001
    """Point to the next useful command."""
    from ..fixer import FIXABLE

    if report.kind != "tabular" or len(report.splits) != 1:
        return
    fixable = [i for i in report.issues if i.code in FIXABLE and i.confidence.value == "confirmed"]
    if fixable:
        console.print(
            f"\n[bold]Next:[/bold] [cyan]datasentry fix {path}[/cyan] can repair "
            f"{len(fixable)} of these automatically and write a script showing every change."
        )


def _write_step_summary(markdown: str) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")


# ----------------------------------------------------------------------------- commands
@app.command()
def inspect(
    path: Annotated[str, typer.Argument(help="A file (CSV, Excel, Parquet, JSON/JSONL, SQLite), a .zip or folder of files, splits or images, a URL, or hf://dataset.")],
    target: TargetOpt = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Where to write the HTML report.")] = Path("datasentry-report.html"),
    json_out: Annotated[Path | None, typer.Option("--json", help="Also write a JSON report here.")] = None,
    no_report: Annotated[bool, typer.Option("--no-report", help="Do not write an HTML report.")] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Terminal output format.")] = OutputFormat.text,
    open_report: Annotated[bool, typer.Option("--open", help="Open the HTML report in a browser.")] = False,
    offline: Annotated[bool, typer.Option("--offline", help="Embed plotly.js in the HTML so it works without internet.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show descriptions and suggested fixes.")] = False,
    config: ConfigOpt = None,
    sample: SampleOpt = None,
    ignore: IgnoreOpt = None,
    disable: DisableOpt = None,
    baseline: BaselineOpt = None,
) -> None:
    """Inspect a dataset, print a summary and write an HTML report."""
    try:
        cfg = _config(config, path, ignore, disable, baseline)
        report = _inspect(path, target, cfg, sample)
        _emit(report, fmt, verbose)
        if fmt == OutputFormat.text:
            _next_steps(path, report)
        if json_out:
            report.to_json(json_out)
        if not no_report and output:
            report.to_html(output, offline=offline)
            if fmt == OutputFormat.text:
                console.print(f"\n[bold]Report:[/bold] {output.resolve()}")
            if open_report:
                webbrowser.open(output.resolve().as_uri())
        _write_step_summary(report.to_markdown())
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def report(
    path: Annotated[str, typer.Argument(help="Dataset to inspect: file, folder, URL or hf://dataset.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file. Defaults to datasentry-report.<ext>.")] = None,
    fmt: Annotated[ReportFormat, typer.Option("--format", "-f", help="Report format.")] = ReportFormat.html,
    target: TargetOpt = None,
    offline: Annotated[bool, typer.Option("--offline", help="Embed plotly.js for offline viewing.")] = False,
    open_report: Annotated[bool, typer.Option("--open", help="Open the report when done.")] = False,
    config: ConfigOpt = None,
    sample: SampleOpt = None,
    ignore: IgnoreOpt = None,
    disable: DisableOpt = None,
    baseline: BaselineOpt = None,
) -> None:
    """Write a full report (HTML, JSON or Markdown) without the terminal summary."""
    try:
        cfg = _config(config, path, ignore, disable, baseline)
        rep = _inspect(path, target, cfg, sample)
        ext = {"html": "html", "json": "json", "markdown": "md"}[fmt.value]
        output = output or Path(f"datasentry-report.{ext}")
        if fmt == ReportFormat.html:
            rep.to_html(output, offline=offline)
        elif fmt == ReportFormat.json:
            rep.to_json(output)
        else:
            output.write_text(rep.to_markdown(), encoding="utf-8")
        console.print(f"Score [bold]{rep.score:.0f}[/bold] ({rep.grade}) · {len(rep.issues)} issues → {output.resolve()}")
        if open_report:
            webbrowser.open(output.resolve().as_uri())
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def compare(
    old: Annotated[Path, typer.Argument(help="The earlier version of the dataset.")],
    new: Annotated[Path, typer.Argument(help="The newer version of the dataset.")],
    target: TargetOpt = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Where to write the HTML comparison.")] = Path("datasentry-compare.html"),
    json_out: Annotated[Path | None, typer.Option("--json", help="Also write JSON here.")] = None,
    no_report: Annotated[bool, typer.Option("--no-report", help="Do not write an HTML report.")] = False,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f")] = OutputFormat.text,
    offline: Annotated[bool, typer.Option("--offline")] = False,
    fail_on_drift: Annotated[bool, typer.Option("--fail-on-drift", help="Exit 1 if any column drifted significantly.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Compare two versions of a dataset: schema, drift, labels and quality."""
    from ..comparison import compare as do_compare
    from .render import render_comparison

    try:
        cfg = resolve_config(config, old)
        with console.status("Comparing…", spinner="dots") if sys.stdout.isatty() else _null():
            cmp = do_compare(old, new, target=target, config=cfg)
        if fmt == OutputFormat.text:
            render_comparison(console, cmp)
        elif fmt == OutputFormat.json:
            sys.stdout.write(cmp.to_json() + "\n")
        elif fmt == OutputFormat.markdown:
            sys.stdout.write(cmp.to_markdown())
        if json_out:
            cmp.to_json(json_out)
        if not no_report and output:
            cmp.to_html(output, offline=offline)
            if fmt == OutputFormat.text:
                console.print(f"\n[bold]Report:[/bold] {output.resolve()}")
        _write_step_summary(cmp.to_markdown())
        if fail_on_drift and any(d.drift == "significant" for d in cmp.column_drift):
            raise typer.Exit(code=1)
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def check(
    path: Annotated[str, typer.Argument(help="Dataset to check: file, folder, URL or hf://dataset.")],
    target: TargetOpt = None,
    min_score: Annotated[float | None, typer.Option("--min-score", help="Fail below this score (0-100).", min=0, max=100)] = None,
    fail_on: Annotated[list[Severity] | None, typer.Option("--fail-on", help="Fail if any issue of this severity exists (repeatable).")] = None,
    confirmed_only: Annotated[bool, typer.Option("--confirmed-only", help="Ignore suspected findings when applying --fail-on.")] = False,
    max_warnings: Annotated[int | None, typer.Option("--max-warnings", min=0)] = None,
    forbid: Annotated[list[str] | None, typer.Option("--forbid", help="Issue code that always fails (glob, repeatable).")] = None,
    report_path: Annotated[Path | None, typer.Option("--report", "-o", help="Also write an HTML report.")] = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="Also write a JSON report.")] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f")] = OutputFormat.text,
    config: ConfigOpt = None,
    sample: SampleOpt = None,
    ignore: IgnoreOpt = None,
    disable: DisableOpt = None,
    baseline: BaselineOpt = None,
) -> None:
    """Quality gate for CI: exit 0 if the dataset passes, 1 if it fails, 2 on errors."""
    from .render import render_gate

    try:
        cfg = _config(config, path, ignore, disable, baseline)
        rep = _inspect(path, target, cfg, sample)
        overrides = {
            "min_score": min_score,
            "fail_on": fail_on,
            "include_suspected": False if confirmed_only else None,
            "max_warnings": max_warnings,
            "forbid": forbid,
        }
        result = rep.evaluate_gate(cfg.gate, **overrides)
        _emit(rep, fmt, verbose=False)
        if fmt == OutputFormat.text:
            render_gate(console, result)
        if report_path:
            rep.to_html(report_path)
        if json_out:
            rep.to_json(json_out)
        status = "✅ passed" if result.passed else "❌ failed: " + "; ".join(result.reasons)
        _write_step_summary(rep.to_markdown() + f"\n**Quality gate {status}**\n")
        raise typer.Exit(code=0 if result.passed else 1)
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def detectors() -> None:
    """List available checks (built-in and plugins)."""
    from rich.table import Table

    from ..detectors import all_detectors

    table = Table(show_header=True, header_style="bold", box=None)
    table.add_column("Name")
    table.add_column("Scope", style="dim")
    table.add_column("What it checks")
    for name, cls in sorted(all_detectors().items(), key=lambda kv: (kv[1].scope, kv[0])):
        table.add_row(name, cls.scope, cls.description)
    console.print(table)


@app.command()
def init(
    path: Annotated[Path, typer.Argument(help="Where to write the config.")] = Path("datasentry.toml"),
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write an example datasentry.toml configuration file."""
    if path.exists() and not force:
        err.print(f"[red]{path} already exists.[/red] Use --force to overwrite.")
        raise typer.Exit(code=2)
    path.write_text(EXAMPLE_CONFIG, encoding="utf-8")
    console.print(f"Wrote {path}")


@app.command()
def fix(
    path: Annotated[str, typer.Argument(help="The table to clean (one file).")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Where to write the cleaned data. Default: <name>.clean.<ext>.")] = None,
    script: Annotated[Path | None, typer.Option("--script", "-s", help="Where to write the cleaning script. Default: <name>.clean.py.")] = None,
    target: TargetOpt = None,
    include_suspected: Annotated[bool, typer.Option("--include-suspected", help="Also fix suspected issues, e.g. -999 used as a missing-value code.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would change without writing anything.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Apply safe fixes and write the cleaned data plus a script that reproduces them.

    Only mechanical fixes are applied: exact duplicates, placeholder values such as
    'N/A', inconsistent spellings, numbers and dates stored as text, empty and constant
    columns. Everything that needs judgement is listed for you to decide.
    """
    from ..fixer import fix as do_fix
    from .render import render_fix

    try:
        cfg = resolve_config(config, path)
        with console.status("Inspecting and fixing…", spinner="dots") if sys.stdout.isatty() else _null():
            result = do_fix(path, target=target, config=cfg, include_suspected=include_suspected)
        render_fix(console, result)
        if dry_run or not result.actions:
            if dry_run:
                console.print("\n[dim]Dry run: nothing was written.[/dim]")
            return
        src = Path(path)
        suffix = src.suffix if src.suffix.lower() in (".csv", ".tsv", ".parquet", ".xlsx", ".json", ".jsonl", ".feather") else ".csv"
        output = output or src.with_name(f"{src.stem}.clean{suffix}")
        script = script or output.with_name(f"{src.stem}.clean.py")
        result.save(output, script=script)
        console.print(f"\n[bold]Cleaned data:[/bold] {output}")
        console.print(f"[bold]Script:[/bold]       {script}  [dim](review it, commit it, re-run it on new data)[/dim]")
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def rename(
    path: Annotated[Path, typer.Argument(help="The folder or .zip whose files need consistent names.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="New folder, or .zip file. Default: <name>-renamed.")] = None,
    pattern: Annotated[str, typer.Option("--pattern", "-p", help="Name pattern using {folder}, {split} and {n}.")] = "{folder}_{n}",
    start: Annotated[int, typer.Option("--start", help="First number.", min=0)] = 1,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show the new names without writing anything.")] = False,
) -> None:
    """Write a copy of a dataset with consistent, numbered file names.

    The original is never changed. Images keep matching their labels and masks, and a
    CSV next to the copy lists every old and new name.
    """
    from ..renamer import rename as do_rename

    try:
        is_zip = path.suffix.lower() == ".zip"
        name = path.stem if is_zip else path.resolve().name
        output = output or path.resolve().with_name(f"{name}-renamed{'.zip' if is_zip else ''}")
        result = do_rename(path, output, pattern=pattern, start=start, dry_run=dry_run)
        changes = list(result.renamed.items())
        for old, new in changes[:10]:
            console.print(f"  {escape(old)} [dim]→[/dim] {escape(new)}", highlight=False)
        if len(changes) > 10:
            console.print(f"  [dim]… and {len(changes) - 10:,} more[/dim]")
        for warning in result.warnings:
            console.print(f"[yellow]▲[/yellow] {escape(warning)}")
        kept = len(result.names) - len(changes)
        console.print(f"\n{len(changes):,} files {'would be ' if dry_run else ''}renamed, {kept:,} kept their name.")
        if dry_run:
            console.print("[dim]Dry run: nothing was written.[/dim]")
        else:
            console.print(f"[bold]Copy:[/bold]  {escape(str(result.output))}")
            console.print(f"[bold]Names:[/bold] {escape(str(result.mapping))}")
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def baseline(
    path: Annotated[str, typer.Argument(help="Data you trust, e.g. your training set.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Where to save the baseline.")] = Path("datasentry.baseline.json"),
    target: TargetOpt = None,
) -> None:
    """Save a baseline (data contract) to check future data against.

    It records each column's type, missing rate, range, categories and distribution.
    Then run: datasentry check NEW_DATA --baseline datasentry.baseline.json
    """
    from ..baseline import create_baseline

    try:
        b = create_baseline(path, target=target)
        b.save(output)
        console.print(f"[green]✓[/green] Baseline of [bold]{b.name}[/bold] ({b.rows:,} rows, {len(b.columns)} columns) → {output}")
        console.print(f"[dim]Check new data with: datasentry check NEW_DATA --baseline {output}[/dim]")
    except DataSentryError as exc:
        _fail(exc)


@app.command()
def demo(
    out: Annotated[Path, typer.Argument(help="Folder for the sample datasets.")] = Path("datasentry-demo"),
    open_report: Annotated[bool, typer.Option("--open/--no-open", help="Open the HTML report.")] = True,
) -> None:
    """Create sample datasets with known problems and inspect one, to see DataSentry in action."""
    from ..core.inspector import inspect as do_inspect
    from ..demo import generate
    from .render import render_report

    with console.status("Creating sample datasets…", spinner="dots") if sys.stdout.isatty() else _null():
        generate(out, quiet=True)
    console.print(f"[green]✓[/green] Sample datasets written to [bold]{out}[/bold]\n")
    report = do_inspect(out / "loans")
    render_report(console, report)
    html = out / "loans-report.html"
    report.to_html(html)
    console.print(f"\n[bold]Report:[/bold] {html.resolve()}")
    if open_report and sys.stdout.isatty():
        webbrowser.open(html.resolve().as_uri())
    console.print(
        "\n[bold]Try next[/bold]\n"
        f"  datasentry inspect {out / 'support_tickets.csv'}       [dim]# personal data in a table[/dim]\n"
        f"  datasentry inspect {out / 'chat_finetune.jsonl'}       [dim]# LLM fine-tuning data[/dim]\n"
        f"  datasentry inspect {out / 'flowers_noisy.csv'}         [dim]# mislabelled rows[/dim]\n"
        f"  datasentry fix {out / 'customers.csv'}                 [dim]# clean a messy table[/dim]\n"
        f"  datasentry baseline {out / 'customers.csv'}            [dim]# save a data contract …[/dim]\n"
        f"  datasentry check {out / 'customers_v2.csv'} -b datasentry.baseline.json  [dim]# … and check new data[/dim]"
    )


@app.command()
def dashboard(
    paths: Annotated[list[Path] | None, typer.Argument(help="Datasets to inspect on startup.")] = None,
    host: Annotated[str, typer.Option(help="Interface to bind. Keep 127.0.0.1 unless you understand the risk.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not open a browser.")] = False,
) -> None:
    """Start the local web dashboard."""
    try:
        import uvicorn

        from ..dashboard.app import create_app
    except ImportError:
        err.print("[red]The dashboard needs extra packages.[/red] Run: pip install fastapi uvicorn")
        raise typer.Exit(code=2) from None
    if host not in ("127.0.0.1", "localhost", "::1"):
        err.print(f"[yellow]Warning: binding to {host} lets other machines read files this user can read.[/yellow]")
    application = create_app(preload=[str(p) for p in paths or []])
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    console.print(f"DataSentry dashboard on [bold]{url}[/bold] (Ctrl+C to stop)")
    if not no_browser:
        webbrowser.open(url)
    uvicorn.run(application, host=host, port=port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    app()
