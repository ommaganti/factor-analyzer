# Factor-exposure analyzer

Regresses individual-stock excess returns on a panel of equity factors and
produces a written + charted report of which factors drive each name.

Two front ends share the same engine:
- **`app.py`** — an interactive Streamlit dashboard (live charts, deployable).
- **`analyze.py`** — a CLI that writes text reports + PNG charts + an HTML report.

## Interactive dashboard

```bash
source .venv/bin/activate
streamlit run app.py
```

Opens at `http://localhost:8501`. Type a ticker, pick a date range and rolling
window, optionally add macro factors and same-sector peers — the analysis
**updates reactively** as you change any control (network fetches are cached, so
reruns stay fast). Tabs: factor loadings + plain-English read, rolling betas,
risk attribution, scenario shocks, peer comparison, and residual PCA. Charts are
interactive (hover, zoom, toggle series). Re-open it any time and it re-fetches
fresh data.

### Deploy to Streamlit Community Cloud (free, auto-updating)

1. Push this repo to GitHub (see below).
2. Go to <https://share.streamlit.io>, sign in with GitHub, **New app**.
3. Pick the repo/branch and set the main file to `app.py`.
4. Deploy. You get a public URL that **redeploys automatically on every push** —
   so the live dashboard always reflects the latest code, and re-fetches market
   data on each visit. `requirements.txt` tells the cloud what to install.

### Put it on GitHub

```bash
cd factor-analyzer
git init && git add . && git commit -m "Factor exposure analyzer"
git branch -M main
git remote add origin https://github.com/<you>/factor-analyzer.git
git push -u origin main
```

`.gitignore` already excludes `.venv/`, `output/`, caches, and Streamlit secrets.

## Factors

From the Ken French daily data library (US, decimal):

| Symbol | Meaning                       |
|--------|-------------------------------|
| Mkt-RF | Market excess return          |
| SMB    | Size (small minus big)        |
| HML    | Value (high B/M minus low)    |
| RMW    | Quality (robust minus weak profitability) |
| CMA    | Investment (conservative minus aggressive) |
| Mom    | Momentum                      |

Plus two ETF-built proxies (because French doesn't publish them):

| Symbol | Construction       | Meaning                       |
|--------|--------------------|-------------------------------|
| LowVol | SPLV − SPY         | Low-volatility tilt           |
| Div    | VYM − SPY          | Dividend / equity-carry proxy |

Note: "carry" is not really an equity factor (it's an FX/futures concept). We
use dividend-yield exposure as the closest equity analog and label it as such.

### Why ETF spreads, not academic factors (a deliberate tradeoff)

`SPLV − SPY` and `VYM − SPY` are **investable ETF return spreads, not
academically constructed factors** in the Fama–French sense. That is a conscious
choice, and it carries costs worth naming up front:

- **Fee drag** — SPLV/VYM charge expense ratios (SPY too, but not identically),
  so the spread is contaminated by a small, roughly constant cost wedge.
- **Tracking error** — an ETF is the fund's *implementation* of an index, not
  the index itself; sampling and rebalancing introduce noise.
- **Provider index methodology** — "low volatility" here means *S&P's* low-vol
  index rules (trailing-vol ranking, rebalance cadence, sector caps), not a
  long/short quintile sort on realized volatility. A purist low-vol factor
  (e.g., BAB — betting-against-beta) would look different.

The upside is that these proxies describe **exposures a real portfolio could
actually hold and trade**, priced daily and available via one reliable data
source (yfinance). For a tool meant to answer "what is this stock's exposure to
a low-vol tilt an investor could buy," an investable proxy is the more honest
instrument than a paper factor. If you want the academic construct instead, swap
in AQR's BAB / QMJ series or build long/short sorts — the regression engine
doesn't care where the factor columns come from.

### Known limitation: history floor ≈ May 2011

Because `build_factor_panel` inner-joins the ETF proxies with the French
factors, **the panel cannot start before SPLV's inception (2011-05-05)** — the
low-vol proxy simply doesn't exist earlier. Request an earlier start (say 2005)
and you silently get ~2011 onward. To avoid that looking like a bug, both the
CLI and the dashboard **warn at runtime** when the requested start is truncated,
and report the actual first date used. Lifting this floor means replacing SPLV
with a longer-history low-vol series (an academic BAB factor goes back to the
1930s; a different low-vol ETF only pushes it a few years).

### Optional macro factors (`--macro`)

| Symbol    | Source          | Transform        | Meaning                 |
|-----------|-----------------|------------------|-------------------------|
| RATES_10Y | FRED `DGS10`    | first difference | 10Y Treasury yield Δ    |
| USD       | FRED `DTWEXBGS` | pct change       | Trade-weighted USD      |
| OIL       | FRED `DCOILWTICO`| pct change      | WTI crude               |
| VIX_CHG   | yfinance `^VIX` | first difference | Volatility / risk aversion |

VIX change stands in for a credit-spread factor: FRED's HY OAS series
(`BAMLH0A0HYM2`) is truncated to ~1.5y through `pandas_datareader`, and the
direct FRED CSV endpoint is unreliable, so VIX (reliably available via yfinance)
carries the same risk-aversion signal. These macro series mix units (yield/vol
in points, USD/oil in %), so interpret their betas accordingly. Any macro series
that doesn't cover ≥95% of the window is dropped with a warning rather than
silently truncating the whole panel.

## Usage

```bash
source .venv/bin/activate
# Single ticker
python analyze.py AAPL

# Explicit peers (rolling betas only computed for the first / target ticker)
python analyze.py AAPL MSFT GOOGL META

# Auto-select same-sector S&P 500 peers
python analyze.py AAPL --auto-peers 4

# Everything: macro factors, residual PCA, scenario shocks, HTML report
python analyze.py AAPL --auto-peers 4 --macro --pca --scenarios --html

# Custom date range / rolling window
python analyze.py AAPL --start 2018-01-01 --end 2024-12-31 --window 126
```

### Flags

| Flag            | Effect                                                        |
|-----------------|---------------------------------------------------------------|
| `--macro`       | Add 10Y Δ, USD, oil, VIX Δ to the factor panel                |
| `--auto-peers N`| Pull N same-sector S&P 500 peers for the target               |
| `--pca`         | PCA on the residual panel (needs ≥3 tickers)                  |
| `--scenarios`   | Expected return under preset factor shocks                    |
| `--html`        | Combined HTML report with embedded charts (print-to-PDF works)|
| `--window D`    | Rolling-beta window in days (default 252)                     |

Outputs land in `./output/`:

- `<TICKER>_report.txt` — plain-English narrative
- `<TICKER>_variance.png` — risk-attribution bar chart (signed; correlated factors can net negative)
- `<TICKER>_rolling_betas.png` + `.csv` — rolling factor betas (target only)
- `<TICKER>_scenarios.png` + `.csv` — scenario shock contributions (with `--scenarios`)
- `peer_comparison.png` + `.csv` — side-by-side bar chart (if peers provided)
- `residual_pca.png` + `_loadings.csv` + `_components.csv` (with `--pca`)
- `<TICKER>_report.html` — combined report (with `--html`)

## Method

For each ticker we regress (using HAC standard errors, lag 5):

```
R_stock - RF = α + β_MktRF·(Mkt-RF) + β_SMB·SMB + β_HML·HML + β_RMW·RMW
             + β_CMA·CMA + β_Mom·Mom + β_LowVol·LowVol + β_Div·Div + ε
```

- Full-sample OLS gives the average exposure across the window.
- Rolling 252-day OLS shows how exposures change over time.
- Variance decomposition splits total return variance into a contribution from
  each factor (using the full factor covariance matrix, so correlated factors
  share credit correctly) plus an idiosyncratic residual. Contributions can be
  negative when correlated factors with opposite-sign betas offset each other —
  the chart is a signed bar chart, not a pie, so this renders correctly.
- Loadings with |t| ≥ 2 are flagged as statistically meaningful in the report.

### Residual PCA (`--pca`)

After regressing out the named factors, PCA on the stacked residual panel
(tickers × time) asks: *do the leftovers still share common structure?* The top
components are latent factors the named set misses — typically a sector or theme
effect. Reported as variance-explained per component plus each ticker's loading.

### Scenario shocks (`--scenarios`)

Given fitted betas, expected return under a named shock = Σ βⱼ · shockⱼ. Presets
include risk-on/off days, a value rally, momentum crash, quality drawdown, and
(with `--macro`) rates +25bp, oil +10%, and a VIX spike. Reported per-factor and
as a total, in daily-return units.

## Possible future adds

- PDF export (currently: open the HTML and print-to-PDF)
- Market-cap-weighted peer selection (currently alphabetical within sector)
- Additional factor data sources (AQR, custom-built factors)
- Newey–West lag selection by autocorrelation rather than fixed lag 5
