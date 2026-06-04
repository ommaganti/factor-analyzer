"""Generate plain-English narrative + charts for a factor fit."""
from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from factor_analyzer import FullSampleFit, ResidualPCA, FACTOR_LABEL


SIG_T = 2.0  # treat |t| >= 2 as statistically meaningful


def _qualitative(beta: float, factor: str) -> str:
    """Plain-language description of a loading."""
    direction = "positive" if beta > 0 else "negative"
    magnitude = abs(beta)
    if magnitude < 0.1:
        size = "negligible"
    elif magnitude < 0.3:
        size = "modest"
    elif magnitude < 0.7:
        size = "meaningful"
    else:
        size = "large"
    label = FACTOR_LABEL.get(factor, factor)
    return f"{size} {direction} loading on {label} (β={beta:+.2f})"


def narrative(fit: FullSampleFit) -> str:
    lines: list[str] = []
    lines.append(f"=== Factor profile: {fit.ticker} ===")
    lines.append(
        f"Fit: R²={fit.r2:.1%} (adj {fit.r2_adj:.1%}), n={fit.n_obs} days, "
        f"annualized alpha = {fit.annual_alpha:+.2%}, "
        f"residual vol = {fit.annual_resid_vol:.1%}"
    )

    betas = fit.params.drop("const")
    tstats = fit.tstats.drop("const")
    sig = tstats.abs() >= SIG_T

    # Rank significant loadings by |beta|
    ordered = betas[sig].reindex(betas[sig].abs().sort_values(ascending=False).index)

    lines.append("")
    if ordered.empty:
        lines.append("No factor loading is statistically significant at |t| >= 2.")
    else:
        lines.append("Statistically significant factor loadings (|t| ≥ 2), by magnitude:")
        for f, b in ordered.items():
            t = tstats[f]
            lines.append(f"  - {_qualitative(b, f)}  [t={t:+.1f}]")

    # Insignificant but noted
    insig = betas[~sig]
    if not insig.empty:
        lines.append("")
        lines.append("Loadings not statistically distinguishable from zero:")
        for f in insig.index:
            lines.append(f"  - {FACTOR_LABEL.get(f, f)}: β={insig[f]:+.2f}, t={tstats[f]:+.1f}")

    # Variance decomposition narrative
    lines.append("")
    lines.append("Risk attribution (share of total return variance):")
    decomp = fit.variance_decomp.sort_values(ascending=False)
    for k, v in decomp.items():
        name = FACTOR_LABEL.get(k, k)
        lines.append(f"  - {name}: {v:.0%}")

    # One-line summary
    lines.append("")
    top = ordered.head(2).index.tolist() if not ordered.empty else []
    if top:
        labels = [FACTOR_LABEL.get(f, f) for f in top]
        directions = ["+" if ordered[f] > 0 else "-" for f in top]
        tagline = ", ".join(f"{d}{l}" for d, l in zip(directions, labels))
        lines.append(f"TL;DR: {fit.ticker} reads primarily as a {tagline} exposure.")
    return "\n".join(lines)


def chart_variance_decomp(fit: FullSampleFit, out: Path) -> None:
    # Bar chart (not pie) — variance contributions can be negative when
    # correlated factors offset each other, and pies can't render that.
    decomp = fit.variance_decomp.sort_values()
    labels = [FACTOR_LABEL.get(k, k) for k in decomp.index]
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in decomp.values]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, decomp.values * 100, color=colors)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Share of total return variance (%)")
    ax.set_title(f"{fit.ticker} — risk attribution")
    for i, v in enumerate(decomp.values):
        ax.text(v * 100, i, f" {v:+.0%}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def chart_rolling_betas(rolling: pd.DataFrame, ticker: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for col in rolling.columns:
        ax.plot(rolling.index, rolling[col], label=FACTOR_LABEL.get(col, col), linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"{ticker} — 252-day rolling factor betas")
    ax.set_ylabel("Beta")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def chart_peer_betas(peer_df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    peer_df.plot(kind="bar", ax=ax)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("Peer comparison — factor loadings")
    ax.set_ylabel("Beta")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def chart_scenarios(scen_df: pd.DataFrame, ticker: str, out: Path) -> None:
    """Bar chart of total expected return contribution per scenario."""
    totals = scen_df["Total"].sort_values()
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in totals.values]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(totals.index, totals.values * 100, color=colors)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Expected daily return (%)")
    ax.set_title(f"{ticker} — scenario shocks")
    for i, v in enumerate(totals.values):
        ax.text(v * 100, i, f" {v*100:+.2f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def chart_pca(pca: ResidualPCA, out: Path) -> None:
    """Two-panel: variance explained + per-ticker loadings on each component."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(pca.explained.index, pca.explained.values * 100, color="#2980b9")
    axes[0].set_ylabel("Variance explained (%)")
    axes[0].set_title("PCA on residuals — variance explained")
    for i, v in enumerate(pca.explained.values):
        axes[0].text(i, v * 100, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=9)

    pca.loadings.plot(kind="bar", ax=axes[1])
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].set_title("Per-ticker loadings on each component")
    axes[1].set_ylabel("Loading")
    axes[1].legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Combined HTML report
# ---------------------------------------------------------------------------
def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _img_tag(path: Path, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{_b64(path)}" />'


def _table_html(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    return df.applymap(lambda v: fmt.format(v) if isinstance(v, (int, float)) else v).to_html(
        classes="data", border=0
    )


def write_html_report(
    outdir: Path,
    target: FullSampleFit,
    peers: list[FullSampleFit],
    scenarios_by_ticker: dict[str, pd.DataFrame],
    pca: ResidualPCA | None,
    has_peer_chart: bool,
    has_rolling_chart: bool,
    date_range: tuple[str, str],
) -> Path:
    css = """
    body { font-family: -apple-system, system-ui, sans-serif; max-width: 1100px;
           margin: 2em auto; padding: 0 1em; color: #222; line-height: 1.5; }
    h1 { border-bottom: 2px solid #2980b9; padding-bottom: 0.2em; }
    h2 { color: #2980b9; margin-top: 2em; }
    h3 { margin-top: 1.5em; }
    pre { background: #f4f6f8; padding: 1em; border-radius: 4px;
          white-space: pre-wrap; font-size: 0.9em; }
    img { max-width: 100%; height: auto; margin: 1em 0; }
    table.data { border-collapse: collapse; margin: 1em 0; font-size: 0.9em; }
    table.data th, table.data td { border: 1px solid #ddd; padding: 4px 10px;
                                   text-align: right; }
    table.data th { background: #f4f6f8; }
    .meta { color: #666; font-size: 0.9em; }
    """
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>Factor analysis — {html.escape(target.ticker)}</title>",
        f"<style>{css}</style></head><body>",
        f"<h1>Factor analysis: {html.escape(target.ticker)}</h1>",
        f"<p class='meta'>Date range: {date_range[0]} → {date_range[1]} "
        f"&middot; generated {datetime.now():%Y-%m-%d %H:%M}</p>",
    ]

    # Target narrative + charts
    parts.append("<h2>Target</h2>")
    parts.append(f"<pre>{html.escape(narrative(target))}</pre>")
    parts.append(_img_tag(outdir / f"{target.ticker}_variance.png", "Variance attribution"))
    if has_rolling_chart:
        parts.append("<h3>Rolling 252-day betas</h3>")
        parts.append(_img_tag(outdir / f"{target.ticker}_rolling_betas.png", "Rolling betas"))

    # Scenarios for target
    if target.ticker in scenarios_by_ticker:
        scen = scenarios_by_ticker[target.ticker]
        parts.append("<h2>Scenario shocks (target)</h2>")
        parts.append(
            "<p class='meta'>Expected daily return contribution if each shock occurred today, "
            "given fitted betas. Shocks are in daily units (e.g., Risk-on day = Mkt-RF +2%).</p>"
        )
        parts.append(_table_html(scen * 100, fmt="{:+.2f}%"))
        parts.append(_img_tag(outdir / f"{target.ticker}_scenarios.png", "Scenarios"))

    # Peers
    if peers:
        parts.append("<h2>Peer comparison</h2>")
        if has_peer_chart:
            parts.append(_img_tag(outdir / "peer_comparison.png", "Peer betas"))
        for p in peers:
            parts.append(f"<h3>{html.escape(p.ticker)}</h3>")
            parts.append(f"<pre>{html.escape(narrative(p))}</pre>")
            parts.append(_img_tag(outdir / f"{p.ticker}_variance.png", f"{p.ticker} variance"))

    # PCA
    if pca is not None:
        parts.append("<h2>PCA on residuals</h2>")
        parts.append(
            "<p class='meta'>After removing exposure to the named factors, do the residuals "
            "still share common structure? Components below are latent factors common to the "
            "cohort. PC1 typically picks up a sector / theme effect that the named factors miss.</p>"
        )
        parts.append("<h3>Variance explained</h3>")
        explained_pct = (pca.explained * 100).to_frame("Variance %")
        parts.append(_table_html(explained_pct, fmt="{:.1f}%"))
        parts.append("<h3>Loadings (how each ticker projects onto each component)</h3>")
        parts.append(_table_html(pca.loadings, fmt="{:+.2f}"))
        parts.append(_img_tag(outdir / "residual_pca.png", "Residual PCA"))

    parts.append("</body></html>")
    out = outdir / f"{target.ticker}_report.html"
    out.write_text("".join(parts))
    return out
