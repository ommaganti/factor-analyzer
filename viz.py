"""Interactive Plotly charts for the factor analyzer (used by the Streamlit app)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from factor_analyzer import FullSampleFit, ResidualPCA, FACTOR_LABEL

POS = "#2563eb"   # blue
NEG = "#dc2626"   # red
GRID = "#e5e7eb"
TEMPLATE = "plotly_white"


def _stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def fig_loadings(fit: FullSampleFit) -> go.Figure:
    """Horizontal bar of factor betas, colored by sign, sorted by |beta|, with
    significance stars and t-stats on hover."""
    betas = fit.params.drop("const")
    tstats = fit.tstats.drop("const")
    pvals = fit.pvalues.drop("const")
    order = betas.abs().sort_values().index  # smallest first -> largest on top
    labels = [FACTOR_LABEL.get(f, f) for f in order]
    vals = betas[order].values
    colors = [POS if v >= 0 else NEG for v in vals]
    text = [f"{betas[f]:+.2f} {_stars(pvals[f])}" for f in order]
    hover = [
        f"<b>{FACTOR_LABEL.get(f, f)}</b><br>β = {betas[f]:+.3f}"
        f"<br>t = {tstats[f]:+.2f}<br>p = {pvals[f]:.3f}"
        for f in order
    ]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=colors, text=text, textposition="outside",
        hovertext=hover, hoverinfo="text",
    ))
    fig.add_vline(x=0, line_width=1, line_color="#111")
    fig.update_layout(
        template=TEMPLATE, height=420,
        title=f"{fit.ticker} — factor loadings (β)  ·  *** p<.01  ** p<.05  * p<.10",
        margin=dict(l=10, r=40, t=50, b=10),
        xaxis_title="Beta (exposure)",
    )
    return fig


def fig_variance(fit: FullSampleFit) -> go.Figure:
    """Signed horizontal bar of variance attribution shares."""
    decomp = fit.variance_decomp.sort_values()
    labels = [FACTOR_LABEL.get(k, k) for k in decomp.index]
    vals = decomp.values * 100
    colors = [POS if v >= 0 else NEG for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:+.0f}%" for v in vals], textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1, line_color="#111")
    fig.update_layout(
        template=TEMPLATE, height=420,
        title=f"{fit.ticker} — risk attribution (share of return variance)",
        margin=dict(l=10, r=40, t=50, b=10),
        xaxis_title="Share of total variance (%)",
    )
    return fig


def fig_rolling(rolling: pd.DataFrame, ticker: str) -> go.Figure:
    """Rolling betas over time, one line per factor."""
    fig = go.Figure()
    for col in rolling.columns:
        fig.add_trace(go.Scatter(
            x=rolling.index, y=rolling[col], mode="lines",
            name=FACTOR_LABEL.get(col, col),
            hovertemplate="%{x|%Y-%m-%d}<br>β=%{y:.2f}<extra>"
                          + FACTOR_LABEL.get(col, col) + "</extra>",
        ))
    fig.add_hline(y=0, line_width=1, line_color="#111")
    fig.update_layout(
        template=TEMPLATE, height=480,
        title=f"{ticker} — rolling factor betas",
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Beta", legend_title="Factor",
        hovermode="x unified",
    )
    return fig


def fig_scenarios(scen: pd.DataFrame, ticker: str) -> go.Figure:
    """Total expected daily return per scenario (signed bars)."""
    totals = scen["Total"].sort_values() * 100
    colors = [POS if v >= 0 else NEG for v in totals.values]
    fig = go.Figure(go.Bar(
        x=totals.values, y=totals.index, orientation="h", marker_color=colors,
        text=[f"{v:+.2f}%" for v in totals.values], textposition="outside",
        hovertemplate="%{y}: %{x:.3f}%<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1, line_color="#111")
    fig.update_layout(
        template=TEMPLATE, height=420,
        title=f"{ticker} — expected daily return under factor shocks",
        margin=dict(l=10, r=40, t=50, b=10),
        xaxis_title="Expected daily return (%)",
    )
    return fig


def fig_peers(peer_df: pd.DataFrame) -> go.Figure:
    """Grouped bars: each factor on x, one bar per ticker."""
    fig = go.Figure()
    for ticker in peer_df.columns:
        fig.add_trace(go.Bar(
            x=peer_df.index, y=peer_df[ticker], name=ticker,
            hovertemplate="%{x}<br>β=%{y:.2f}<extra>" + ticker + "</extra>",
        ))
    fig.add_hline(y=0, line_width=1, line_color="#111")
    fig.update_layout(
        template=TEMPLATE, height=460, barmode="group",
        title="Peer comparison — factor loadings",
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Beta", legend_title="Ticker",
        xaxis_tickangle=-30,
    )
    return fig


def fig_pca_explained(pca: ResidualPCA) -> go.Figure:
    vals = pca.explained.values * 100
    fig = go.Figure(go.Bar(
        x=list(pca.explained.index), y=vals, marker_color=POS,
        text=[f"{v:.1f}%" for v in vals], textposition="outside",
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        template=TEMPLATE, height=360,
        title="Residual PCA — variance explained per component",
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Variance explained (%)",
    )
    return fig


def fig_pca_loadings(pca: ResidualPCA) -> go.Figure:
    """Grouped bars: tickers on x, one bar per component."""
    fig = go.Figure()
    for pc in pca.loadings.columns:
        fig.add_trace(go.Bar(
            x=list(pca.loadings.index), y=pca.loadings[pc], name=pc,
            hovertemplate="%{x}<br>loading=%{y:.2f}<extra>" + pc + "</extra>",
        ))
    fig.add_hline(y=0, line_width=1, line_color="#111")
    fig.update_layout(
        template=TEMPLATE, height=360, barmode="group",
        title="Residual PCA — per-ticker loadings",
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Loading", legend_title="Component",
    )
    return fig
