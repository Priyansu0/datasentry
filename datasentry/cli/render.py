"""Rich terminal rendering for the CLI."""

from __future__ import annotations

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .._utils import human_bytes, pct, plural
from ..models import ComparisonReport, GateResult, Report

SEV_STYLE = {"critical": "bold red", "warning": "bold yellow", "info": "cyan"}
SEV_ICON = {"critical": "✖", "warning": "▲", "info": "●"}


def _score_style(score: float) -> str:
    return "bold green" if score >= 80 else "bold yellow" if score >= 60 else "bold red"


def render_report(console: Console, report: Report, *, max_issues: int = 25, verbose: bool = False) -> None:
    head = Text()
    head.append(f"{report.score:.0f}", style=_score_style(report.score))
    head.append("/100  ", style="dim")
    head.append(f"grade {report.grade}", style=_score_style(report.score))
    head.append("   ")
    head.append(f"{SEV_ICON['critical']} {len(report.critical)} critical  ", style=SEV_STYLE["critical"])
    head.append(f"{SEV_ICON['warning']} {len(report.warnings)} warnings  ", style=SEV_STYLE["warning"])
    head.append(f"{SEV_ICON['info']} {len(report.info)} info", style=SEV_STYLE["info"])

    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim")
    facts.add_column()
    facts.add_row("Source", report.source)
    if report.kind == "image" and report.image_profile:
        ip = report.image_profile
        facts.add_row("Images", f"{ip.total_images:,} ({ip.readable_images:,} readable, {human_bytes(ip.total_bytes)})")
        if len(ip.splits) > 1:
            facts.add_row("Splits", ", ".join(f"{k} {v:,}" for k, v in ip.splits.items()))
    elif report.kind == "files" and report.files_profile:
        fp = report.files_profile
        facts.add_row("Files", fp.summary())
        facts.add_row("Sizes", f"{human_bytes(fp.min_bytes)} to {human_bytes(fp.max_bytes)}, "
                      f"median {human_bytes(fp.median_bytes)}")
    else:
        multi = len(report.splits) > 1
        for s in report.splits:
            label = f"Split {s.name}" if multi else "Shape"
            dupes = f"{plural(s.duplicate_rows, 'duplicate')} inside" if multi else plural(s.duplicate_rows, "duplicate row")
            facts.add_row(label, f"{s.rows:,} rows × {s.columns} columns · {pct(s.missing_fraction)} missing · {dupes}")
        shared = report.rows_shared_across_splits
        if shared is not None:
            facts.add_row("Across splits", Text(
                f"{plural(shared, 'row')} also in another split" if shared else "no rows shared between splits",
                style="bold red" if shared else "",
            ))
    if report.kind != "files" and report.files_profile:
        facts.add_row("Files", report.files_profile.summary())
    if report.target:
        facts.add_row("Target", report.target + (" (inferred)" if report.target_inferred else ""))
    facts.add_row("Time", f"{report.duration_seconds:.2f}s")

    console.print(Panel(Group(head, Text(""), facts), title=f"[bold]DataSentry · {report.name}",
                        title_align="left", border_style="blue"))

    if report.issues:
        table = Table(show_header=True, header_style="bold", box=None, pad_edge=False, expand=True)
        table.add_column("", width=2)
        table.add_column("Issue", ratio=1)
        table.add_column("Category", style="dim", no_wrap=True, min_width=12)
        table.add_column("Confidence", style="dim", no_wrap=True, min_width=10)
        for issue in report.issues[:max_issues]:
            sev = issue.severity.value
            title = Text(issue.title)
            if issue.split:
                title.append(f"  [{issue.split}]", style="dim")
            if verbose:
                title.append("\n" + issue.description, style="dim")
                if issue.suggestion:
                    title.append("\n→ " + issue.suggestion, style="green")
            table.add_row(Text(SEV_ICON[sev], style=SEV_STYLE[sev]), title, issue.category.value,
                          "suspected" if issue.confidence.value == "suspected" else "confirmed")
        console.print(table)
        if len(report.issues) > max_issues:
            console.print(f"[dim]… and {len(report.issues) - max_issues} more (see the HTML or JSON report)[/dim]")
    else:
        console.print("[bold green]✓ No issues found.[/bold green]")
    for note in report.notes:
        console.print(f"[dim]ℹ {note}[/dim]")
    for s in report.skipped_detectors:
        if s.reason.startswith("failed"):
            console.print(f"[yellow]! Check '{s.detector}' {s.reason}[/yellow]")


def render_gate(console: Console, result: GateResult) -> None:
    if result.passed:
        console.print(f"[bold green]✓ Quality gate passed[/bold green] (score {result.score:.0f})")
    else:
        console.print("[bold red]✖ Quality gate failed[/bold red]")
        for reason in result.reasons:
            console.print(f"  [red]•[/red] {reason}")


def render_comparison(console: Console, cmp: ComparisonReport) -> None:
    head = Text()
    head.append(f"{cmp.old_score:.0f}", style=_score_style(cmp.old_score))
    head.append(" → ")
    head.append(f"{cmp.new_score:.0f}", style=_score_style(cmp.new_score))
    head.append(f"  ({cmp.score_delta:+.1f})   ", style="green" if cmp.score_delta >= 0 else "red")
    unit = {"image": "images", "files": "files"}.get(cmp.kind, "rows")
    head.append(f"{cmp.old_rows:,} → {cmp.new_rows:,} {unit}   ")
    head.append(f"{len(cmp.drifted_columns)} drifted · {len(cmp.new_issues)} new issues · "
                f"{len(cmp.resolved_issues)} resolved", style="dim")
    console.print(Panel(head, title=f"[bold]DataSentry · {cmp.old_name} → {cmp.new_name}",
                        title_align="left", border_style="blue"))
    if not cmp.changes:
        console.print("[green]No meaningful changes detected.[/green]")
    for c in cmp.changes:
        sev = c.severity.value
        console.print(Text.assemble((SEV_ICON[sev] + " ", SEV_STYLE[sev]), (c.title, "bold"), ("  " + c.description, "dim")))


def render_fix(console: Console, result) -> None:  # noqa: ANN001
    """Show what ``datasentry fix`` changed and what still needs a decision."""
    if result.actions:
        console.print(f"[bold]Applied {len(result.actions)} safe fix{'es' if len(result.actions) != 1 else ''}[/bold]")
        for a in result.actions:
            tag = " [yellow](suspected)[/yellow]" if a.confidence.value == "suspected" else ""
            console.print(f"  [green]✓[/green] {a.title}{tag}")
    else:
        console.print("[green]Nothing to fix automatically.[/green]")
    if result.needs_review:
        console.print(f"\n[bold]Needs your decision ({len(result.needs_review)})[/bold]")
        for i in result.needs_review:
            hint = " [dim](re-run with --include-suspected to apply)[/dim]" if i.code == "missing.sentinel" else ""
            console.print(Text.assemble((SEV_ICON[i.severity] + " ", SEV_STYLE[i.severity]), i.title), end="")
            console.print(hint)
            if i.suggestion:
                console.print(f"    [dim]{i.suggestion}[/dim]")
    if result.after is not None:
        delta = result.after.score - result.before.score
        console.print(
            f"\nScore [bold]{result.before.score:.0f}[/bold] → [bold]{result.after.score:.0f}[/bold] "
            f"([green]{delta:+.0f}[/green])" if delta >= 0 else
            f"\nScore {result.before.score:.0f} → {result.after.score:.0f} ({delta:+.0f})"
        )

