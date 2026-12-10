"""Plotly figures for HTML reports.

Colours come from a CVD-validated categorical palette, used in fixed slot
order. Sequential encodings use a single blue ramp; correlations use a
blue↔red diverging scale with a neutral grey midpoint.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from ..models import ColumnDrift, ImageProfile, Report

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
DIVERGING = [
    [0.0, "#0e3d7e"], [0.25, "#519ced"], [0.5, "#efefef"], [0.75, "#f08a8b"], [1.0, "#a8282a"],
]
SEQUENTIAL = [[0.0, "#cce3fd"], [0.5, "#338ced"], [1.0, "#0e3d7e"]]
PLOTLY_CONFIG = {"displaylogo": False, "responsive": True,
                 "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}


def _layout(fig: go.Figure, title: str | None = None, height: int = 300, **kw: Any) -> go.Figure:
    kw.setdefault("bargap", 0.25)
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": INK}, "x": 0, "xanchor": "left"} if title else None,
        height=height,
        margin={"l": 8, "r": 8, "t": 36 if title else 8, "b": 8},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": "Inter, -apple-system, Segoe UI, Roboto, sans-serif", "size": 12, "color": INK_2},
        hoverlabel={"bgcolor": SURFACE, "bordercolor": GRID, "font": {"color": INK}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        **kw,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    return fig


def to_div(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG)


def missing_chart(report: Report) -> str | None:
    rows = []
    for split in report.splits:
        for c in split.column_profiles:
            if c.missing:
                rows.append((split.name, c.name, c.missing_fraction))
    if not rows:
        return None
    fig = go.Figure()
    names = list(dict.fromkeys(r[0] for r in rows))
    order = sorted({r[1] for r in rows}, key=lambda c: max(r[2] for r in rows if r[1] == c))
    for idx, split in enumerate(names):
        data = {r[1]: r[2] for r in rows if r[0] == split}
        fig.add_bar(
            y=order, x=[data.get(c, 0) * 100 for c in order], orientation="h", name=split,
            marker={"color": SERIES[idx % len(SERIES)], "cornerradius": 4},
            hovertemplate="%{y}: %{x:.1f}% missing<extra>" + split + "</extra>",
        )
    _layout(fig, "Missing values by column", height=max(220, 26 * len(order) * max(1, len(names)) + 80),
            showlegend=len(names) > 1, barmode="group")
    fig.update_xaxes(title_text="% of rows missing", ticksuffix="%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return to_div(fig)


def target_chart(report: Report) -> str | None:
    if not report.target or not report.splits:
        return None
    fig = go.Figure()
    any_data = False
    for idx, split in enumerate(report.splits[:3]):
        col = split.column(report.target)
        if not col or not col.histogram or col.histogram.get("type") != "bar":
            continue
        any_data = True
        fig.add_bar(
            x=col.histogram["labels"], y=col.histogram["counts"], name=split.name,
            marker={"color": SERIES[idx], "cornerradius": 4},
            hovertemplate="%{x}: %{y:,}<extra>" + split.name + "</extra>",
        )
    if not any_data:
        return None
    _layout(fig, f"Target distribution — {report.target}", height=300,
            showlegend=len(report.splits) > 1, barmode="group")
    fig.update_xaxes(type="category")
    return to_div(fig)


def correlation_chart(report: Report) -> str | None:
    split = report.splits[0] if report.splits else None
    corr = split.correlations if split else None
    if not corr or len(corr["columns"]) < 2:
        return None
    cols = corr["columns"]
    size = min(720, max(260, 36 * len(cols) + 120))
    fig = go.Figure(go.Heatmap(
        z=corr["matrix"], x=cols, y=cols, zmin=-1, zmax=1, zmid=0, colorscale=DIVERGING,
        xgap=2, ygap=2, hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>",
        colorbar={"thickness": 10, "outlinewidth": 0, "tickvals": [-1, 0, 1]},
    ))
    _layout(fig, f"Correlation (Spearman) — {split.name}" if len(report.splits) > 1 else "Correlation (Spearman)",
            height=size)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return to_div(fig)


def column_charts(report: Report, limit: int = 24) -> list[dict[str, str]]:
    """Small distribution charts for each column of the first split."""
    if not report.splits:
        return []
    split = report.splits[0]
    out = []
    for col in split.column_profiles:
        h = col.histogram
        if not h:
            continue
        fig = go.Figure()
        if h["type"] == "hist":
            edges = h["edges"]
            centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:], strict=False)]
            widths = [(b - a) for a, b in zip(edges[:-1], edges[1:], strict=False)]
            fig.add_bar(
                x=centers, y=h["counts"], width=widths, marker={"color": SERIES[0], "line": {"width": 0}},
                customdata=list(zip(edges[:-1], edges[1:], strict=False)),
                hovertemplate="%{customdata[0]:.4g} – %{customdata[1]:.4g}: %{y:,}<extra></extra>",
            )
            _layout(fig, height=190, bargap=0.04)
        elif h["type"] == "time":
            fig.add_bar(x=h["edges"][:-1], y=h["counts"], marker={"color": SERIES[0]},
                        hovertemplate="%{x}: %{y:,}<extra></extra>")
            _layout(fig, height=190, bargap=0.04)
        else:
            labels, counts = h["labels"][:12], h["counts"][:12]
            fig.add_bar(
                y=labels[::-1], x=counts[::-1], orientation="h",
                marker={"color": SERIES[0], "cornerradius": 4},
                hovertemplate="%{y}: %{x:,}<extra></extra>",
            )
            _layout(fig, height=max(150, 22 * len(labels) + 40))
            fig.update_yaxes(type="category", showgrid=False)
            fig.update_xaxes(showgrid=True, gridcolor=GRID)
        fig.update_layout(showlegend=False)
        out.append({"column": col.name, "kind": col.kind, "html": to_div(fig)})
        if len(out) >= limit:
            break
    return out


def image_class_chart(ip: ImageProfile) -> str | None:
    if not ip.classes or all(list(c) == ["(unlabeled)"] for c in ip.classes.values()):
        return None
    labels = sorted({k for c in ip.classes.values() for k in c})
    fig = go.Figure()
    for idx, (split, counts) in enumerate(list(ip.classes.items())[:3]):
        fig.add_bar(
            x=labels, y=[counts.get(lbl, 0) for lbl in labels], name=split,
            marker={"color": SERIES[idx], "cornerradius": 4},
            hovertemplate="%{x}: %{y:,} images<extra>" + split + "</extra>",
        )
    _layout(fig, "Images per class", height=320, showlegend=len(ip.classes) > 1, barmode="group")
    fig.update_xaxes(type="category")
    return to_div(fig)


def image_size_chart(ip: ImageProfile) -> str | None:
    if not ip.size_samples:
        return None
    xs = [s[0] for s in ip.size_samples]
    ys = [s[1] for s in ip.size_samples]
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker={"color": SERIES[0], "size": 8, "opacity": 0.55, "line": {"width": 1, "color": SURFACE}},
        hovertemplate="%{x} × %{y} px<extra></extra>",
    ))
    _layout(fig, "Image dimensions" + (" (sample of 2,000)" if ip.total_images > 2000 else ""), height=320)
    fig.update_xaxes(title_text="width (px)", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text="height (px)")
    return to_div(fig)


def drift_chart(drift: ColumnDrift) -> str | None:
    old, new = drift.old_distribution, drift.new_distribution
    if not old or not new:
        return None
    fig = go.Figure()
    for idx, (label, dist) in enumerate((("old", old), ("new", new))):
        fig.add_bar(
            x=dist["labels"], y=dist["share"], name=label,
            marker={"color": SERIES[idx], "cornerradius": 4},
            hovertemplate="%{x}: %{y:.1%}<extra>" + label + "</extra>",
        )
    _layout(fig, height=220, barmode="group", showlegend=True)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(type="category")
    return to_div(fig)


def psi_chart(drifts: list[ColumnDrift]) -> str | None:
    scored = [d for d in drifts if d.psi is not None]
    if not scored:
        return None
    scored = sorted(scored, key=lambda d: d.psi or 0)[-30:]
    color = {"none": "#9dc8f7", "moderate": "#f2a600", "significant": "#dc3c3d"}
    fig = go.Figure(go.Bar(
        y=[d.column for d in scored], x=[d.psi for d in scored], orientation="h",
        marker={"color": [color[d.drift] for d in scored], "cornerradius": 4},
        customdata=[d.drift for d in scored],
        hovertemplate="%{y}: PSI %{x:.3f} (%{customdata})<extra></extra>",
    ))
    _layout(fig, "Distribution shift by column (PSI)", height=max(220, 24 * len(scored) + 80))
    fig.add_vline(x=0.1, line={"color": INK_2, "dash": "dot", "width": 1})
    fig.add_vline(x=0.25, line={"color": INK_2, "dash": "dash", "width": 1})
    fig.update_xaxes(showgrid=True, gridcolor=GRID, title_text="PSI  (0.10 moderate · 0.25 significant)")
    fig.update_yaxes(showgrid=False)
    return to_div(fig)
