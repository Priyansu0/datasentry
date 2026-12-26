"""Plain-text summaries (used by ``print(report)`` and logs)."""

from __future__ import annotations

from .._utils import human_bytes, pct, plural
from ..models import ComparisonReport, Report

ICON = {"critical": "[CRITICAL]", "warning": "[WARNING] ", "info": "[INFO]    "}


def report_text(report: Report, max_issues: int = 20) -> str:
    lines = [
        f"DataSentry report: {report.name}",
        f"Score: {report.score:.0f}/100 (grade {report.grade})  ·  "
        f"{len(report.critical)} critical, {len(report.warnings)} warnings, {len(report.info)} info",
    ]
    if report.kind == "image" and report.image_profile:
        ip = report.image_profile
        lines.append(
            f"Images: {ip.total_images:,} ({ip.readable_images:,} readable, {human_bytes(ip.total_bytes)})"
            + (f"  ·  splits: {', '.join(f'{k}={v:,}' for k, v in ip.splits.items())}" if len(ip.splits) > 1 else "")
        )
    elif report.kind != "files":
        for s in report.splits:
            lines.append(
                f"Split '{s.name}': {s.rows:,} rows × {s.columns} columns, "
                f"{pct(s.missing_fraction)} missing cells, {plural(s.duplicate_rows, 'duplicate row')}"
                + (" inside the split" if len(report.splits) > 1 else "")
            )
        shared = report.rows_shared_across_splits
        if shared is not None:
            lines.append(
                f"Across splits: {plural(shared, 'row')} also in another split" if shared
                else "Across splits: no rows shared between splits"
            )
    if report.files_profile:
        lines.append(f"Files: {report.files_profile.summary()}")
    if report.target:
        lines.append(f"Target: {report.target}" + (" (inferred)" if report.target_inferred else ""))
    lines.append("")
    if not report.issues:
        lines.append("No issues found.")
    for issue in report.issues[:max_issues]:
        tag = f" ({issue.confidence.value})" if issue.confidence.value == "suspected" else ""
        split = f" [{issue.split}]" if issue.split else ""
        lines.append(f"{ICON[issue.severity.value]} {issue.title}{split}{tag}")
    if len(report.issues) > max_issues:
        lines.append(f"... and {len(report.issues) - max_issues} more")
    return "\n".join(lines)


def comparison_text(cmp: ComparisonReport) -> str:
    lines = [
        f"DataSentry comparison: {cmp.old_name} → {cmp.new_name}",
        f"Score: {cmp.old_score:.0f} → {cmp.new_score:.0f} ({cmp.score_delta:+.1f})",
        f"Rows: {cmp.old_rows:,} → {cmp.new_rows:,}",
    ]
    if cmp.added_columns:
        lines.append("Added columns: " + ", ".join(cmp.added_columns))
    if cmp.removed_columns:
        lines.append("Removed columns: " + ", ".join(cmp.removed_columns))
    drifted = cmp.drifted_columns
    if drifted:
        lines.append(
            "Drifted columns: "
            + ", ".join(f"{d.column} ({d.drift}, PSI {d.psi:.2f})" for d in drifted[:10] if d.psi is not None)
        )
    lines.append(f"New issues: {len(cmp.new_issues)}  ·  Resolved issues: {len(cmp.resolved_issues)}")
    for c in cmp.changes[:15]:
        lines.append(f"{ICON[c.severity.value]} {c.title}")
    return "\n".join(lines)
