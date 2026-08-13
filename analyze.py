"""CLI for the factor-exposure analyzer.

Usage:
  python analyze.py AAPL                          # target only
  python analyze.py AAPL MSFT XOM                 # explicit peers
  python analyze.py AAPL --auto-peers 5           # same-sector peers from S&P 500
  python analyze.py AAPL --macro --pca --scenarios --html
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

import data as data_mod
import factor_analyzer as fa
import report


def parse_args() -> argparse.Namespace:
    today = date.today()
    default_start = today - timedelta(days=365 * data_mod.DEFAULT_LOOKBACK_YEARS)
    p = argparse.ArgumentParser(description="Factor-exposure analyzer.")
    p.add_argument("tickers", nargs="+",
                   help="Stock tickers. First = target; rest = explicit peers.")
    p.add_argument("--start", default=str(default_start), help="Start date YYYY-MM-DD.")
    p.add_argument("--end", default=str(today), help="End date YYYY-MM-DD.")
    p.add_argument("--window", type=int, default=252, help="Rolling-beta window (days).")
    p.add_argument("--outdir", default="output", help="Where to write outputs.")
    p.add_argument("--macro", action="store_true",
                   help="Include macro factors: 10Y yield Δ, USD, oil (FRED) + VIX Δ (yfinance).")
    p.add_argument("--auto-peers", type=int, default=0, metavar="N",
                   help="Auto-select N same-sector S&P 500 peers for the target.")
    p.add_argument("--pca", action="store_true",
                   help="Run PCA on the residual panel (needs ≥3 tickers).")
    p.add_argument("--scenarios", action="store_true",
                   help="Run preset scenario shocks against fitted betas.")
    p.add_argument("--html", action="store_true",
                   help="Write a combined HTML report (open in browser).")
    return p.parse_args()


def resolve_tickers(args: argparse.Namespace) -> list[str]:
    tickers = list(args.tickers)
    if args.auto_peers > 0:
        target = tickers[0]
        sector = data_mod.get_sector(target)
        if sector is None:
            print(f"[warn] could not look up sector for {target}; skipping auto-peers")
        else:
            peers = data_mod.find_peers(target, args.auto_peers)
            new_peers = [p for p in peers if p not in tickers]
            print(f"  {target} sector: {sector}; auto-peers: {new_peers}")
            tickers.extend(new_peers)
    return tickers


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    print(f"Fetching factor panel {args.start} → {args.end} ...")
    factors = data_mod.build_factor_panel(args.start, args.end)
    print(f"  equity factor panel: {len(factors)} days, "
          f"columns: {list(factors.columns)}")
    trunc = data_mod.start_truncation_note(factors, args.start)
    if trunc:
        print(f"  [note] {trunc}")
    if args.macro:
        macro = data_mod.fetch_macro_factors(args.start, args.end, calendar=factors.index)
        if macro.empty or macro.shape[1] == 0:
            print("  [macro] no macro factors available; using equity factors only")
        else:
            factors = factors.join(macro, how="inner").dropna()
            print(f"  + macro factors: {list(macro.columns)} "
                  f"(panel now {len(factors)} days)")

    tickers = resolve_tickers(args)
    print(f"  tickers: {tickers}")

    fits: list[fa.FullSampleFit] = []
    scenarios_by_ticker: dict[str, pd.DataFrame] = {}

    for i, ticker in enumerate(tickers):
        print(f"\nFetching {ticker} ...")
        try:
            r = data_mod.fetch_stock_returns(ticker, args.start, args.end)
        except Exception as e:
            print(f"  [skip {ticker}] {e}")
            continue
        y, X = data_mod.align_excess_returns(r, factors)
        print(f"  {ticker}: {len(y)} aligned days")

        fit = fa.full_sample_regression(y, X)
        fits.append(fit)

        text = report.narrative(fit)
        print()
        print(text)
        (outdir / f"{ticker}_report.txt").write_text(text + "\n")
        report.chart_variance_decomp(fit, outdir / f"{ticker}_variance.png")

        if args.scenarios:
            scen = fa.run_scenarios(fit)
            scenarios_by_ticker[ticker] = scen
            scen.to_csv(outdir / f"{ticker}_scenarios.csv")
            report.chart_scenarios(scen, ticker, outdir / f"{ticker}_scenarios.png")
            print("\nScenarios (expected daily return contribution):")
            print((scen * 100).round(3).to_string())

        if i == 0:
            print(f"\nComputing rolling betas (window={args.window}) ...")
            roll = fa.rolling_betas(y, X, window=args.window)
            roll.to_csv(outdir / f"{ticker}_rolling_betas.csv")
            report.chart_rolling_betas(roll, ticker, outdir / f"{ticker}_rolling_betas.png")

    has_peer_chart = False
    if len(fits) > 1:
        peer_df = fa.peer_comparison(fits[0], fits[1:])
        peer_df.to_csv(outdir / "peer_comparison.csv")
        report.chart_peer_betas(peer_df, outdir / "peer_comparison.png")
        has_peer_chart = True
        print("\nPeer comparison (factor betas):")
        print(peer_df.round(2).to_string())

    pca = None
    if args.pca:
        pca = fa.residual_pca(fits, n_components=3)
        if pca is None:
            print("\n[pca] need ≥3 tickers with overlapping residuals; skipped.")
        else:
            print("\nResidual PCA — variance explained:")
            print((pca.explained * 100).round(1).to_string())
            print("\nLoadings:")
            print(pca.loadings.round(2).to_string())
            pca.loadings.to_csv(outdir / "residual_pca_loadings.csv")
            pca.components.to_csv(outdir / "residual_pca_components.csv")
            report.chart_pca(pca, outdir / "residual_pca.png")

    if args.html and fits:
        out = report.write_html_report(
            outdir=outdir,
            target=fits[0],
            peers=fits[1:],
            scenarios_by_ticker=scenarios_by_ticker,
            pca=pca,
            has_peer_chart=has_peer_chart,
            has_rolling_chart=True,
            date_range=(args.start, args.end),
        )
        print(f"\nHTML report: {out.resolve()}")

    print(f"\nDone. Outputs in {outdir.resolve()}")


if __name__ == "__main__":
    main()
