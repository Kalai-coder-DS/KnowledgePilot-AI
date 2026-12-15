"""Plotly chart helpers that follow the app theme.

Every chart is a single series in the theme accent, with a recessive grid, text in
the theme's text colours, hover tooltips, and no dual axes. Pages pair each chart
with a "Show data" table so nothing depends on colour or hover alone.
"""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from knowledgepilot.ui.theme import palette

CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def _layout(fig: go.Figure, height: int, x_title: str = "", y_title: str = "") -> go.Figure:
    c = palette()
    grid = "rgba(143,179,184,0.18)" if c["bg"].startswith("#07") else "rgba(38,51,46,0.12)"
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": c["text"], "size": 13},
        hoverlabel={
            "bgcolor": c["bg-glow"],
            "font": {"color": c["text"]},
            "bordercolor": c["border"],
        },
        showlegend=False,
        bargap=0.35,
        barcornerradius=4,
    )
    axis = {
        "gridcolor": grid,
        "zerolinecolor": grid,
        "linecolor": grid,
        "tickfont": {"color": c["text-2"]},
        "title_font": {"color": c["text-2"], "size": 12},
    }
    fig.update_xaxes(title_text=x_title, **axis)
    fig.update_yaxes(title_text=y_title, **axis)
    return fig


def bar_by_day(days: Sequence, values: Sequence[int], label: str, height: int = 240) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=list(days),
            y=list(values),
            marker_color=palette()["accent"],
            width=[0.7 * 86_400_000] * len(values),  # 70% of a day, so bars stay readable
            hovertemplate=f"%{{x|%d %b %Y}}<br>%{{y}} {label}<extra></extra>",
        )
    )
    fig.update_xaxes(tickformat="%d %b", type="date")
    fig.update_yaxes(rangemode="tozero", tickformat="d", dtick=None)
    return _layout(fig, height)


def hbar(
    labels: Sequence[str], values: Sequence[float], unit: str, height: int | None = None
) -> go.Figure:
    """Horizontal bars, largest at the top, value printed at the bar end."""
    labels = [_short(x) for x in labels]
    fig = go.Figure(
        go.Bar(
            x=list(values)[::-1],
            y=labels[::-1],
            orientation="h",
            marker_color=palette()["accent"],
            text=[f"{v:g}" for v in list(values)[::-1]],
            textposition="outside",
            cliponaxis=False,
            textfont={"color": palette()["text"]},
            hovertemplate=f"%{{y}}<br>%{{x}} {unit}<extra></extra>",
        )
    )
    fig.update_xaxes(rangemode="tozero", showgrid=False, showticklabels=False)
    return _layout(fig, height or 40 * len(labels) + 50)


def histogram(
    values: Sequence[float],
    x_title: str,
    bins: int = 20,
    marker: float | None = None,
    marker_label: str = "",
    height: int = 240,
) -> go.Figure:
    c = palette()
    fig = go.Figure(
        go.Histogram(
            x=list(values),
            nbinsx=bins,
            marker_color=c["accent"],
            marker_line={"color": c["bg"], "width": 2},
            hovertemplate=f"{x_title} %{{x}}<br>%{{y}} answers<extra></extra>",
        )
    )
    if marker is not None:
        fig.add_vline(x=marker, line={"color": c["text-2"], "dash": "dash", "width": 2})
        fig.add_annotation(
            x=marker,
            y=1,
            yref="paper",
            text=marker_label,
            showarrow=False,
            xanchor="left",
            xshift=6,
            font={"color": c["text-2"], "size": 12},
        )
    fig.update_yaxes(rangemode="tozero", tickformat="d")
    return _layout(fig, height, x_title=x_title, y_title="Count")


def _short(text: str, limit: int = 42) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
