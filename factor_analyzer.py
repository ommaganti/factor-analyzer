"""OLS factor-exposure regressions + rolling betas + variance decomp + PCA + scenarios."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS


FACTOR_LABEL = {
    "Mkt-RF": "Market",
    "SMB": "Size",
    "HML": "Value",
    "RMW": "Quality",
    "CMA": "Investment",
    "Mom": "Momentum",
    "LowVol": "Low Volatility",
    "Div": "Dividend / Carry",
    # Macro
    "RATES_10Y": "10Y Yield Δ",
    "USD": "USD",
    "OIL": "Oil",
    "VIX_CHG": "VIX Δ",
}


@dataclass
class FullSampleFit:
    ticker: str
    params: pd.Series          # coefficients incl. alpha
    tstats: pd.Series
    pvalues: pd.Series
    r2: float
    r2_adj: float
    n_obs: int
    annual_alpha: float        # alpha * 252
    annual_resid_vol: float    # residual std * sqrt(252)
    variance_decomp: pd.Series # share of total return variance from each factor (+ Idio)
    resid: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


def full_sample_regression(y: pd.Series, X: pd.DataFrame) -> FullSampleFit:
    Xc = sm.add_constant(X)
    fit = sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    betas = fit.params.drop("const")
    factor_cov = X.cov()
    # Contribution of factor i to Var(y): sum_j beta_i * beta_j * Cov(F_i, F_j)
    contrib = pd.Series(
        {f: float(betas[f] * (factor_cov.loc[f] * betas).sum()) for f in betas.index}
    )
    total_var = float(y.var())
    idio_var = max(total_var - contrib.sum(), 0.0)
    decomp = pd.concat([contrib, pd.Series({"Idiosyncratic": idio_var})])
    decomp = decomp / decomp.sum()

    resid = pd.Series(fit.resid, index=y.index, name=str(y.name))

    return FullSampleFit(
        ticker=str(y.name),
        params=fit.params,
        tstats=fit.tvalues,
        pvalues=fit.pvalues,
        r2=float(fit.rsquared),
        r2_adj=float(fit.rsquared_adj),
        n_obs=int(fit.nobs),
        annual_alpha=float(fit.params["const"]) * 252,
        annual_resid_vol=float(np.std(fit.resid)) * np.sqrt(252),
        variance_decomp=decomp,
        resid=resid,
    )


def rolling_betas(y: pd.Series, X: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Rolling OLS betas (per factor) using a fixed window."""
    Xc = sm.add_constant(X)
    res = RollingOLS(y, Xc, window=window, min_nobs=window).fit()
    return res.params.drop(columns="const").dropna(how="all")


def peer_comparison(target: FullSampleFit, peers: list[FullSampleFit]) -> pd.DataFrame:
    """Stack beta vectors for the target and peers for side-by-side comparison."""
    cols = {target.ticker: target.params.drop("const")}
    for p in peers:
        cols[p.ticker] = p.params.drop("const")
    df = pd.DataFrame(cols)
    df.index = [FACTOR_LABEL.get(i, i) for i in df.index]
    return df


# ---------------------------------------------------------------------------
# PCA on the residual panel: find latent factors common to a group of stocks
# *after* removing exposure to the named factors.
# ---------------------------------------------------------------------------
@dataclass
class ResidualPCA:
    explained: pd.Series        # share of variance per component (sorted)
    loadings: pd.DataFrame      # tickers x components
    components: pd.DataFrame    # time x components (the latent factor series)


def residual_pca(fits: list[FullSampleFit], n_components: int = 3) -> ResidualPCA | None:
    """Run PCA on the residual panel. Returns None if too few stocks."""
    if len(fits) < 3:
        return None
    panel = pd.concat({f.ticker: f.resid for f in fits}, axis=1).dropna()
    if panel.shape[0] < 60 or panel.shape[1] < 3:
        return None

    X = panel.values
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD: Xc = U S Vt; columns of V are component directions
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = (S ** 2) / max(Xc.shape[0] - 1, 1)
    explained = var / var.sum()

    k = min(n_components, len(S))
    comp_names = [f"PC{i+1}" for i in range(k)]
    # Loadings: how each ticker projects onto each component (rows = tickers)
    loadings = pd.DataFrame(Vt[:k].T, index=panel.columns, columns=comp_names)
    # Component time series
    components = pd.DataFrame(U[:, :k] * S[:k], index=panel.index, columns=comp_names)

    return ResidualPCA(
        explained=pd.Series(explained[:k], index=comp_names),
        loadings=loadings,
        components=components,
    )


# ---------------------------------------------------------------------------
# Scenario shocks. Given fitted betas, expected return contribution under a
# named shock = sum_f beta_f * shock_f. We report per-factor contributions
# and the total. Daily-units shocks (not annualized).
# ---------------------------------------------------------------------------
SCENARIOS: dict[str, dict[str, float]] = {
    "Risk-on day":      {"Mkt-RF": +0.02, "HML": +0.005, "Mom": +0.005, "LowVol": -0.005},
    "Risk-off day":     {"Mkt-RF": -0.02, "HML": -0.005, "Mom": -0.005, "LowVol": +0.005},
    "Value rally":      {"HML": +0.01},
    "Momentum crash":   {"Mom": -0.02},
    "Quality drawdown": {"RMW": -0.01},
    # Macro scenarios (only active if --macro is on; missing factors are ignored)
    "Rates +25bp":      {"RATES_10Y": +0.25, "Mkt-RF": -0.005},
    "Oil +10%":         {"OIL": +0.10},
    "VIX spike":        {"VIX_CHG": +5.0,    "Mkt-RF": -0.02},
}


def run_scenarios(fit: FullSampleFit) -> pd.DataFrame:
    """Return a (scenario x [contributions..., Total]) DataFrame of expected returns."""
    betas = fit.params.drop("const")
    rows = {}
    for name, shocks in SCENARIOS.items():
        contribs = {f: betas[f] * s for f, s in shocks.items() if f in betas.index}
        if not contribs:
            continue
        row = pd.Series(contribs)
        row["Total"] = row.sum()
        rows[name] = row
    df = pd.DataFrame(rows).T.fillna(0.0)
    # Rename to friendly factor labels (keep Total at the end)
    cols = [c for c in df.columns if c != "Total"]
    df = df[cols + ["Total"]]
    df.columns = [FACTOR_LABEL.get(c, c) for c in df.columns]
    return df
