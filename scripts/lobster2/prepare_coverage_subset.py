#!/usr/bin/env python3
"""Create a validated, explicitly excluded-ticker subset without re-downloading.

The original 80-stock OFI and _INCOMPLETE Yahoo CSV are left untouched.
Example (EA delisted in 2026, vendor may omit historical data):
  python scripts/lobster2/prepare_coverage_subset.py \
    --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
    --prices team_results_regular/daily_prices_with_SPY_INCOMPLETE.csv \
    --exclude EA \
    --output-ofi team_results_regular/ofi_per_depth_79stocks_5min_stacked.csv \
    --output-prices team_results_regular/daily_prices_with_SPY_79stocks.csv

Raises an error if ANY other required stock or SPY price is missing.
The resulting narrower universe is an exploratory coverage subset and must
be documented as such; excluding delisted names can introduce selection bias.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fetch_daily_ohlc_yahoo import ofi_calendar, validate_prices


def make_subset(ofi_path: Path, prices_path: Path, excluded: list[str],
                out_ofi: Path, out_prices: Path, market: str = "SPY") -> dict:
    exclusions = set(str(x).upper().strip() for x in excluded)
    if not exclusions or "" in exclusions or market.upper() in exclusions:
        raise ValueError("Specify at least one stock to exclude; benchmark cannot be excluded")
    if any(p.resolve() in {ofi_path.resolve(), prices_path.resolve()}
           for p in [out_ofi, out_prices]):
        raise ValueError("Output paths must not overwrite either original input")
    if out_ofi.resolve() == out_prices.resolve():
        raise ValueError("OFI and price output paths must differ")

    days, tickers = ofi_calendar(ofi_path)
    unknown = exclusions.difference(tickers)
    if unknown:
        raise ValueError(f"Unknown OFI tickers to exclude: {sorted(unknown)}")
    retained = [t for t in tickers if t not in exclusions]
    if len(retained) < 10:
        raise ValueError("At least 10 stock tickers must remain")
    original = pd.read_csv(ofi_path)
    subset = original[["minute", *retained]].copy()
    px = pd.read_csv(prices_path, dtype={"ticker": str})
    px["ticker"] = px.ticker.str.upper().str.strip()
    px = px.loc[px["ticker"].isin([*retained, market])].copy()
    # The saver will never promote a partially missing file to a usable input.
    checks = validate_prices(px, days, retained, market)
    out_ofi.parent.mkdir(parents=True, exist_ok=True)
    out_prices.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(out_ofi, index=False)
    px.to_csv(out_prices, index=False)

    report = {
        **checks,
        "excluded_from_ofi_and_ohlc": sorted(exclusions),
        "original_stock_count": len(tickers),
        "retained_stock_count": len(retained),
        "source_ofi": str(ofi_path),
        "source_prices": str(prices_path),
        "output_ofi": str(out_ofi),
        "output_prices": str(out_prices),
        "warning": "Coverage exclusion changes research universe and may introduce "
                   "selection bias; use full-universe licensed prices when possible.",
    }
    metadata = out_prices.with_suffix(".coverage.json")
    metadata.write_text(json.dumps(report, indent=2) + "\n")
    print("VALIDATED:", len(retained), "stocks plus", market,
          "for", checks["required_price_sessions"], "sessions")
    print("Saved:", out_ofi)
    print("Saved:", out_prices)
    print("Excluded:", ", ".join(sorted(exclusions)))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ofi", required=True, type=Path)
    p.add_argument("--prices", required=True, type=Path)
    p.add_argument("--exclude", required=True, nargs="+",
                   help="Stock ticker(s) to exclude, never benchmark")
    p.add_argument("--output-ofi", required=True, type=Path)
    p.add_argument("--output-prices", required=True, type=Path)
    p.add_argument("--benchmark", default="SPY")
    args = p.parse_args()
    make_subset(args.ofi, args.prices, args.exclude,
                args.output_ofi, args.output_prices, args.benchmark)


if __name__ == "__main__":
    main()
