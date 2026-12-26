"""Markdown summaries — used for GitHub Actions job summaries and PR comments."""

from __future__ import annotations

from .._utils import pct
from ..models import ComparisonReport, Report

EMOJI = {"critical": "🔴", "warning": "🟠", "info": "🔵"}


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def report_markdown(report: Report, max_issues: int = 30) -> str:
    out = [
        f"## DataSentry: `{report.name}` — {report.score:.0f}/100 (grade {report.grade})",
        "",
        f"**{len(report.critical)}** critical · **{len(report.warnings)}** warnings · "
        f"**{len(report.info)}** info",
        "",
    ]
    if report.splits:
        out += ["| Split | Rows | Columns | Missing cells | Duplicate rows |", "|---|---:|---:|---:|---:|"]
        out += [
            f"| {s.name} | {s.rows:,} | {s.columns} | {pct(s.missing_fraction)} | {s.duplicate_rows:,} |"
            for s in report.splits
        ]
        out.append("")
        shared = report.rows_shared_across_splits
        if shared is not None:
            out += [
                "Duplicate rows are counted inside each split. "
                + (f"**{shared:,} rows also appear in another split** (leakage)." if shared
                   else "No rows are shared between splits."),
                "",
            ]
    if report.image_profile:
        ip = report.image_profile
        out += [f"Images: **{ip.total_images:,}** ({ip.readable_images:,} readable)", ""]
    if report.files_profile:
        out += [f"Files: {report.files_profile.summary()}", ""]
    if report.issues:
        out += ["| | Issue | Confidence | Category | Split |", "|---|---|---|---|---|"]
        for i in report.issues[:max_issues]:
            out.append(
                f"| {EMOJI[i.severity.value]} | {_cell(i.title)} | {i.confidence.value} | "
                f"{i.category.value} | {i.split or ''} |"
            )
        if len(report.issues) > max_issues:
            out.append(f"\n_…and {len(report.issues) - max_issues} more. See the full HTML report._")
    else:
        out.append("✅ No issues found.")
    return "\n".join(out) + "\n"


def comparison_markdown(cmp: ComparisonReport) -> str:
    out = [
        f"## DataSentry comparison: `{cmp.old_name}` → `{cmp.new_name}`",
        "",
        f"Score **{cmp.old_score:.0f} → {cmp.new_score:.0f}** ({cmp.score_delta:+.1f}) · "
        f"{ {'image': 'images', 'files': 'files'}.get(cmp.kind, 'rows')} {cmp.old_rows:,} → {cmp.new_rows:,} · "
        f"{len(cmp.drifted_columns)} drifted columns · {len(cmp.new_issues)} new issues · "
        f"{len(cmp.resolved_issues)} resolved",
        "",
    ]
    if cmp.changes:
        out += ["| | Change |", "|---|---|"]
        out += [f"| {EMOJI[c.severity.value]} | {_cell(c.title)} |" for c in cmp.changes]
    return "\n".join(out) + "\n"
