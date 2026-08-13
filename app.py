"""Interactive factor-exposure dashboard.

Run locally:   streamlit run app.py
Deploy:        push to GitHub, connect the repo on https://share.streamlit.io
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

import data as data_mod
import factor_analyzer as fa
import report
import viz

st.set_page_config(page_title="Factor Exposure Analyzer", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------
# Cached data loaders (only the slow network fetches are cached)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60)
def load_factors(start: str, end: str) -> pd.DataFrame:
    return data_mod.build_factor_panel(start, end)


@st.cache_data(show_spinner=False, ttl=60 * 60)
def load_macro(start: str, end: str, calendar: tuple) -> pd.DataFrame:
    cal = pd.DatetimeIndex(pd.to_datetime(list(calendar)))
    return data_mod.fetch_macro_factors(start, end, calendar=cal)


@st.cache_data(show_spinner=False, ttl=60 * 60)
def load_stock(ticker: str, start: str, end: str) -> pd.Series:
    return data_mod.fetch_stock_returns(ticker, start, end)


@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def load_sector(ticker: str):
    return data_mod.get_sector(ticker)


@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def load_peers(ticker: str, n: int) -> list[str]:
    return data_mod.find_peers(ticker, n)


def fit_ticker(ticker: str, factors: pd.DataFrame, start: str, end: str) -> fa.FullSampleFit:
    r = load_stock(ticker, start, end)
    y, X = data_mod.align_excess_returns(r, factors)
    return fa.full_sample_regression(y, X), y, X


def headline(fit: fa.FullSampleFit) -> str:
    betas = fit.params.drop("const")
    tstats = fit.tstats.drop("const")
    sig = betas[tstats.abs() >= 2.0]
    if sig.empty:
        return "No factor exposure is statistically significant over this window."
    top = sig.reindex(sig.abs().sort_values(ascending=False).index).head(2)
    bits = []
    for f, b in top.items():
        label = fa.FACTOR_LABEL.get(f, f)
        bits.append(f"{'+' if b > 0 else '−'}{label}")
    return f"Primarily a {' , '.join(bits)} name."


# --------------------------------------------------------------------------
# Sidebar controls (batched in a form so we fetch only on submit)
# --------------------------------------------------------------------------
st.sidebar.title("📊 Factor Analyzer")
st.sidebar.caption("Regress a stock's returns on equity (+ macro) factors.")

# Widgets live directly in the sidebar (no form) so any change reruns the
# analysis reactively. Network fetches are cached, so reruns stay snappy.
today = date.today()
ticker = st.sidebar.text_input("Target ticker", "AAPL").strip().upper()
c1, c2 = st.sidebar.columns(2)
start = c1.date_input("Start", today - timedelta(days=365 * data_mod.DEFAULT_LOOKBACK_YEARS))
end = c2.date_input("End", today)
window = st.sidebar.slider("Rolling window (days)", 60, 504, 252, step=21)
macro = st.sidebar.checkbox("Include macro factors (10Y, USD, oil, VIX)", value=False)
st.sidebar.markdown("**Peers**")
auto_n = st.sidebar.number_input("Auto same-sector S&P 500 peers", 0, 10, 0)
manual = st.sidebar.text_input("…or list peers (space/comma separated)", "")

if not ticker:
    st.title("Factor Exposure Analyzer")
    st.info("Enter a ticker in the sidebar to begin.")
    st.stop()

p = dict(
    ticker=ticker, start=str(start), end=str(end),
    window=window, macro=macro, auto_n=int(auto_n), manual=manual,
)

# --------------------------------------------------------------------------
# Load data + fit target
# --------------------------------------------------------------------------
try:
    with st.spinner("Fetching factor panel…"):
        factors = load_factors(p["start"], p["end"])
        trunc = data_mod.start_truncation_note(factors, p["start"])
        if trunc:
            st.warning(trunc)
        macro_note = ""
        if p["macro"]:
            m = load_macro(p["start"], p["end"], tuple(factors.index))
            if not m.empty:
                factors = factors.join(m, how="inner").dropna()
                macro_note = f"  ·  macro: {', '.join(m.columns)}"
            else:
                macro_note = "  ·  macro unavailable (data source down)"
except Exception as e:
    st.error(f"Could not load factor data: {e}")
    st.stop()

try:
    with st.spinner(f"Fitting {ticker}…"):
        fit, y, X = fit_ticker(ticker, factors, p["start"], p["end"])
except Exception as e:
    st.error(f"Could not fetch/fit **{ticker}**: {e}")
    st.stop()

# Resolve peers
peer_list: list[str] = []
if p["manual"]:
    peer_list += [t.strip().upper() for t in p["manual"].replace(",", " ").split()]
if p["auto_n"] > 0:
    sector = load_sector(ticker)
    auto = load_peers(ticker, p["auto_n"]) if sector else []
    peer_list += [t for t in auto if t not in peer_list]
peer_list = [t for t in peer_list if t and t != ticker]

# --------------------------------------------------------------------------
# Header + metric cards
# --------------------------------------------------------------------------
st.title(f"{ticker}  ·  factor profile")
st.markdown(f"#### {headline(fit)}")
st.caption(
    f"{p['start']} → {p['end']}  ·  {fit.n_obs} trading days  ·  "
    f"{X.shape[1]} factors{macro_note}"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("R² (adj)", f"{fit.r2:.0%}", f"adj {fit.r2_adj:.0%}")
m2.metric("Annualized α", f"{fit.annual_alpha:+.1%}")
m3.metric("Residual vol", f"{fit.annual_resid_vol:.0%}")
m4.metric("Idiosyncratic share", f"{fit.variance_decomp.get('Idiosyncratic', 0):.0%}")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tabs = st.tabs(["Profile", "Rolling betas", "Risk attribution", "Scenarios", "Peers", "PCA"])

with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(viz.fig_loadings(fit), use_container_width=True)
    with right:
        st.markdown("**Plain-English read**")
        st.code(report.narrative(fit), language=None)

with tabs[1]:
    with st.spinner("Computing rolling betas…"):
        roll = fa.rolling_betas(y, X, window=p["window"])
    if roll.empty:
        st.warning("Not enough history for this rolling window. Lower the window or widen the date range.")
    else:
        st.plotly_chart(viz.fig_rolling(roll, ticker), use_container_width=True)
        st.caption(f"Each point is an OLS fit over the trailing {p['window']} trading days.")

with tabs[2]:
    st.plotly_chart(viz.fig_variance(fit), use_container_width=True)
    st.caption(
        "Shares can be negative when correlated factors with opposite-sign betas "
        "offset each other. 'Idiosyncratic' is what the factors don't explain."
    )

with tabs[3]:
    scen = fa.run_scenarios(fit)
    st.plotly_chart(viz.fig_scenarios(scen, ticker), use_container_width=True)
    st.dataframe((scen * 100).round(3).rename(columns=lambda c: f"{c} %"), width="stretch")
    st.caption("Expected daily return contribution if each shock occurred today, given fitted betas.")

with tabs[4]:
    if not peer_list:
        st.info("Add peers (manually or via auto same-sector) in the sidebar to compare.")
        peer_fits = []
    else:
        peer_fits = []
        failed = []
        with st.spinner(f"Fitting peers: {', '.join(peer_list)}…"):
            for t in peer_list:
                try:
                    pf, _, _ = fit_ticker(t, factors, p["start"], p["end"])
                    peer_fits.append(pf)
                except Exception:
                    failed.append(t)
        if failed:
            st.warning(f"Skipped (no data): {', '.join(failed)}")
        if peer_fits:
            peer_df = fa.peer_comparison(fit, peer_fits)
            st.plotly_chart(viz.fig_peers(peer_df), use_container_width=True)
            st.dataframe(peer_df.round(2), width="stretch")

with tabs[5]:
    # Need target + peers for residual PCA
    all_fits = [fit]
    if peer_list:
        for t in peer_list:
            try:
                pf, _, _ = fit_ticker(t, factors, p["start"], p["end"])
                all_fits.append(pf)
            except Exception:
                pass
    pca = fa.residual_pca(all_fits, n_components=3)
    if pca is None:
        st.info("Residual PCA needs ≥3 tickers with overlapping history. Add peers in the sidebar.")
    else:
        st.plotly_chart(viz.fig_pca_explained(pca), use_container_width=True)
        st.plotly_chart(viz.fig_pca_loadings(pca), use_container_width=True)
        st.caption(
            "PCA on the residuals (after removing named-factor exposure): do the "
            "leftovers still share structure? PC1 is usually a sector/theme effect."
        )

st.sidebar.caption("Data: Ken French library, FRED, yfinance. Educational use only.")
