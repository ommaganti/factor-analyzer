"""Data fetching: Ken French factors + stock returns + ETF-proxy factors + macro."""
from __future__ import annotations

from functools import lru_cache
from io import StringIO
from pathlib import Path

import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yfinance as yf
from pandas_datareader import data as pdr


def _retrying_session(total: int = 1, backoff: float = 0.5) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=total, backoff_factor=backoff,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s

# Default lookback window, shared by every entry point (CLI + dashboard) so the
# two can't drift out of sync. Change it here and both update.
DEFAULT_LOOKBACK_YEARS = 5

# Ken French daily 5-factor set + momentum, in percent. We convert to decimal.
FF5_DAILY = "F-F_Research_Data_5_Factors_2x3_daily"
MOM_DAILY = "F-F_Momentum_Factor_daily"

# ETF proxies for factors French doesn't publish (or publishes weakly):
#  - Low volatility:  SPLV minus SPY
#  - Dividend / carry: VYM minus SPY
# These are investable ETF return spreads, not academically constructed factors.
# The binding history constraint is SPLV's inception (2011-05-05): because the
# panel inner-joins on overlapping dates, no analysis can start before then.
LOWVOL_LONG, LOWVOL_SHORT = "SPLV", "SPY"
DIV_LONG, DIV_SHORT = "VYM", "SPY"
PROXY_HISTORY_FLOOR = "2011-05-05"  # SPLV inception; earliest usable panel date


def _ff_to_decimal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    return df / 100.0


def fetch_french_factors(start: str, end: str) -> pd.DataFrame:
    """Returns daily factor returns in decimal: Mkt-RF, SMB, HML, RMW, CMA, Mom, RF."""
    ff5 = pdr.DataReader(FF5_DAILY, "famafrench", start, end)[0]
    mom = pdr.DataReader(MOM_DAILY, "famafrench", start, end)[0]
    mom.columns = ["Mom"]
    out = ff5.join(mom, how="inner")
    return _ff_to_decimal(out)


def _adj_close(ticker: str, start: str, end: str) -> pd.Series:
    df = yf.download(
        ticker, start=start, end=end,
        auto_adjust=True, progress=False, threads=False,
    )
    if df.empty:
        raise ValueError(f"No price data for {ticker}")
    # yfinance may return a MultiIndex when a single ticker is passed in a list.
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.name = ticker
    return close


def fetch_stock_returns(ticker: str, start: str, end: str) -> pd.Series:
    px = _adj_close(ticker, start, end)
    r = px.pct_change().dropna()
    r.name = ticker
    return r


def fetch_proxy_factors(start: str, end: str) -> pd.DataFrame:
    """Build LowVol = SPLV - SPY and Div = VYM - SPY return series."""
    splv = _adj_close(LOWVOL_LONG, start, end).pct_change()
    spy = _adj_close(LOWVOL_SHORT, start, end).pct_change()
    vym = _adj_close(DIV_LONG, start, end).pct_change()
    df = pd.concat(
        {"LowVol": splv - spy, "Div": vym - spy},
        axis=1,
    ).dropna()
    return df


def build_factor_panel(start: str, end: str) -> pd.DataFrame:
    """Combine French + proxy factors on overlapping dates.

    Columns: Mkt-RF, SMB, HML, RMW, CMA, Mom, LowVol, Div, RF
    """
    ff = fetch_french_factors(start, end)
    proxies = fetch_proxy_factors(start, end)
    panel = ff.join(proxies, how="inner")
    return panel


def start_truncation_note(panel: pd.DataFrame, requested_start: str) -> str | None:
    """If the panel begins meaningfully later than requested (because of the
    SPLV history floor), return a human-readable note; else None.

    Callers surface this however suits them (print for the CLI, st.warning for
    the dashboard) so a user who asks for 2005 isn't left thinking they got a bug.
    """
    if panel.empty:
        return None
    req = pd.Timestamp(requested_start)
    actual = panel.index.min()
    # Tolerate a week of slack for weekends/holidays before calling it truncation.
    if actual > req + pd.Timedelta(days=7):
        return (
            f"Requested start {req.date()} but the factor panel begins "
            f"{actual.date()} — bounded by the SPLV low-vol proxy inception "
            f"(~{PROXY_HISTORY_FLOOR}). Using {actual.date()} onward."
        )
    return None


def align_excess_returns(stock_ret: pd.Series, factors: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Align dates and convert stock returns to excess-over-RF."""
    df = factors.join(stock_ret.rename("R"), how="inner").dropna()
    y = df["R"] - df["RF"]
    y.name = stock_ret.name
    X = df.drop(columns=["R", "RF"])
    return y, X


# ---------------------------------------------------------------------------
# Macro factors (FRED). Yields and spreads use first-differences (in pct points);
# USD and oil use pct change. These mix units, so interpret betas accordingly.
# ---------------------------------------------------------------------------
MACRO_SERIES = {
    "RATES_10Y":  ("DGS10",         "diff"),  # 10Y Treasury yield (%) — FRED
    "USD":        ("DTWEXBGS",      "pct"),   # Trade-weighted USD — FRED
    "OIL":        ("DCOILWTICO",    "pct"),   # WTI crude spot — FRED
}
# VIX change replaces the FRED HY spread (which pdr truncates to ~1.5y).
# VIX captures the same risk-aversion signal and is reliably available via yfinance.
VIX_TICKER = "^VIX"


# Circuit breaker: once FRED proves unreachable in a run, stop retrying it for
# the remaining series so we fail fast instead of timing out once per series.
_FRED_DOWN = False


def _fetch_fred_csv(code: str, start: str, end: str) -> pd.Series:
    """Fetch a FRED series via the public CSV endpoint, falling back to pdr.

    pandas_datareader truncates some series (e.g. BAMLH0A0HYM2 only returns
    a recent slice). The CSV endpoint serves the full requested range but
    sometimes drops connections — retry, then fall back to pdr. If FRED is
    fully unreachable, return an empty Series so the caller can skip this
    factor rather than crashing, and trip a circuit breaker so subsequent
    series don't each pay the full timeout.
    """
    global _FRED_DOWN
    empty = pd.Series(dtype=float, name=code)
    if _FRED_DOWN:
        return empty

    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={code}&cosd={start}&coed={end}"
    )
    # 1) Try the CSV endpoint (full history, but flaky from some networks).
    try:
        resp = _retrying_session().get(url, timeout=8)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text), na_values=["."])
        # FRED switched the date column name; handle either.
        date_col = "observation_date" if "observation_date" in df.columns else "DATE"
        df = df.rename(columns={date_col: "date", df.columns[1]: "value"})
        df["date"] = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        s = df.set_index("date")["value"].dropna()
        s.name = code
        return s
    except Exception as e:
        print(f"  [fred-csv {code}] failed ({type(e).__name__}); trying pandas_datareader")

    # 2) Fall back to pandas_datareader. This can ALSO fail if FRED is fully
    #    unreachable — catch it, trip the breaker, and return empty.
    try:
        s = pdr.DataReader(code, "fred", start, end).iloc[:, 0].dropna()
        s.index = pd.to_datetime(s.index)
        s.name = code
        return s
    except Exception as e:
        print(f"  [fred {code}] unavailable ({type(e).__name__}); skipping FRED macro factors")
        _FRED_DOWN = True
        return empty


def fetch_macro_factors(start: str, end: str, calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Return a DataFrame of macro factor changes/returns.

    Each FRED series has slightly different holidays. To avoid the inner-join
    catastrophe, fetch the levels, reindex to a shared calendar (the equity
    factor panel if provided), forward-fill levels, then compute changes.
    Also pulls VIX from yfinance and computes daily change (risk-aversion proxy).
    """
    levels: dict[str, pd.Series] = {}
    transforms: dict[str, str] = {}
    for name, (fred_code, tfm) in MACRO_SERIES.items():
        s = _fetch_fred_csv(fred_code, start, end)
        if s.empty:
            continue  # FRED unreachable for this series — skip, don't crash
        levels[name] = s
        transforms[name] = tfm

    # VIX from yfinance (independent source, usually reachable even when FRED is down)
    try:
        vix = _adj_close(VIX_TICKER, start, end)
        levels["VIX_CHG"] = vix
        transforms["VIX_CHG"] = "diff"
    except Exception as e:
        print(f"  [vix] could not fetch ^VIX ({type(e).__name__}); skipping VIX_CHG")

    if not levels:
        print("  [macro] no macro series could be fetched; proceeding without macro factors")
        return pd.DataFrame()

    df = pd.concat(levels, axis=1)
    df.index = pd.to_datetime(df.index)

    if calendar is not None:
        df = df.reindex(calendar).ffill()

    out = pd.DataFrame(index=df.index)
    for name, tfm in transforms.items():
        if tfm == "diff":
            out[name] = df[name].diff()
        elif tfm == "pct":
            out[name] = df[name].pct_change()
        else:
            raise ValueError(tfm)

    # Drop series with insufficient coverage instead of letting one short series
    # collapse the joined panel. Keep only series that cover ≥ 95% of the calendar.
    if calendar is not None:
        min_rows = int(0.95 * len(calendar))
        keep = [c for c in out.columns if out[c].notna().sum() >= min_rows]
        dropped = [c for c in out.columns if c not in keep]
        if dropped:
            print(f"  [macro] dropping short-coverage series: {dropped}")
        out = out[keep]

    return out.dropna()


# ---------------------------------------------------------------------------
# Sector lookup + auto-peer selection
# ---------------------------------------------------------------------------
_SP500_CACHE = Path(__file__).parent / ".sp500_cache.csv"


def fetch_sp500_constituents() -> pd.DataFrame:
    """Return S&P 500 constituents with Symbol + GICS Sector. Cached locally."""
    if _SP500_CACHE.exists():
        return pd.read_csv(_SP500_CACHE)
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    # Wikipedia rejects requests without a User-Agent.
    resp = _retrying_session().get(url, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
    df.to_csv(_SP500_CACHE, index=False)
    return df


@lru_cache(maxsize=128)
def get_sector(ticker: str) -> str | None:
    """Look up the GICS sector for a ticker. Tries S&P 500 table first, then yfinance.info."""
    sp = fetch_sp500_constituents()
    hit = sp[sp["Symbol"].str.upper() == ticker.upper()]
    if not hit.empty:
        return str(hit["GICS Sector"].iloc[0])
    try:
        info = yf.Ticker(ticker).info
        return info.get("sector")
    except Exception:
        return None


def find_peers(ticker: str, n: int = 5) -> list[str]:
    """Return up to n same-sector S&P 500 peers (excluding the target)."""
    sector = get_sector(ticker)
    if not sector:
        return []
    sp = fetch_sp500_constituents()
    cohort = sp[(sp["GICS Sector"] == sector) & (sp["Symbol"].str.upper() != ticker.upper())]
    # Stable, alphabetical pick — keeps runs reproducible without a market-cap fetch
    return cohort["Symbol"].head(n).tolist()
