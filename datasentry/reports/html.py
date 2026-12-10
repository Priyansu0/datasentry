"""Self-contained HTML reports rendered with Jinja2 and Plotly."""

from __future__ import annotations

import html as _html
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from .. import __version__
from .._utils import human_bytes, num, pct
from ..models import ComparisonReport, Report
from . import charts

_env = Environment(
    loader=PackageLoader("datasentry", "reports/templates"),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)
_env.filters["pct"] = pct
_env.filters["bytes"] = human_bytes
_env.filters["num"] = lambda v: "—" if v is None else num(v)
_env.filters["intc"] = lambda v: "—" if v is None else f"{int(v):,}"


def _plotly_script(offline: bool) -> str:
    if offline:
        from plotly.offline import get_plotlyjs

        return f"<script>{get_plotlyjs()}</script>"
    from plotly.offline import get_plotlyjs_version

    return f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js" charset="utf-8"></script>'


def _write(text: str, path: str | Path | None) -> str:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return text


def _ring(score: float) -> dict:
    color = "#0aac23" if score >= 80 else "#fbb315" if score >= 60 else "#dc3c3d"
    circumference = 2 * 3.14159 * 52
    return {"color": color, "dash": f"{circumference * score / 100:.1f} {circumference:.1f}"}


def render_report(report: Report, path: str | Path | None = None, *, offline: bool = False) -> str:
    ctx = {
        "r": report,
        "version": __version__,
        "plotly": _plotly_script(offline),
        "ring": _ring(report.score),
        "counts": {
            "critical": len(report.critical), "warning": len(report.warnings), "info": len(report.info),
        },
        "charts": {
            "missing": charts.missing_chart(report),
            "target": charts.target_chart(report),
            "correlation": charts.correlation_chart(report),
            "columns": charts.column_charts(report),
            "image_classes": charts.image_class_chart(report.image_profile) if report.image_profile else None,
            "image_sizes": charts.image_size_chart(report.image_profile) if report.image_profile else None,
        },
    }
    text = _env.get_template("report.html.j2").render(**ctx)
    return _write(text, path)


def render_comparison(cmp: ComparisonReport, path: str | Path | None = None, *, offline: bool = False) -> str:
    drift_charts = {d.column: charts.drift_chart(d) for d in cmp.drifted_columns[:20]}
    ctx = {
        "c": cmp,
        "version": __version__,
        "plotly": _plotly_script(offline),
        "old_ring": _ring(cmp.old_score),
        "new_ring": _ring(cmp.new_score),
        "psi_chart": charts.psi_chart(cmp.column_drift),
        "drift_charts": drift_charts,
    }
    text = _env.get_template("compare.html.j2").render(**ctx)
    return _write(text, path)


def report_notebook_html(report: Report) -> str:
    """Compact summary for Jupyter's rich display."""
    color = _ring(report.score)["color"]
    sev_color = {"critical": "#dc3c3d", "warning": "#c98a00", "info": "#666666"}
    rows = "".join(
        f"<tr><td style='color:{sev_color[i.severity.value]};font-weight:600;padding:2px 8px'>"
        f"{i.severity.value}</td><td style='padding:2px 8px'>{_html.escape(i.title)}</td>"
        f"<td style='padding:2px 8px;color:#666'>{i.confidence.value}</td></tr>"
        for i in report.issues[:15]
    )
    more = f"<p style='color:#666'>…and {len(report.issues) - 15} more</p>" if len(report.issues) > 15 else ""
    return (
        "<div style='font-family:-apple-system,Segoe UI,sans-serif;max-width:860px'>"
        f"<h3 style='margin:0 0 4px'>DataSentry · {_html.escape(report.name)}</h3>"
        f"<p style='margin:0 0 8px'><b style='font-size:22px;color:{color}'>{report.score:.0f}</b>/100 "
        f"(grade {report.grade}) · {len(report.critical)} critical · {len(report.warnings)} warnings · "
        f"{len(report.info)} info · {report.rows:,} rows</p>"
        f"<table style='border-collapse:collapse'>{rows}</table>{more}"
        "<p style='color:#666;font-size:12px'>Use <code>report.to_html('report.html')</code> for the full report.</p>"
        "</div>"
    )
