#!/usr/bin/env python3
"""Download *provisional* daily OHLC for a wide OFI panel plus SPY.

This is an OPTIONAL research convenience, not the lab's licensed reference feed.
Uses Yahoo Finance (via yfinance) split-adjusted historical Open/Close
(auto_adjust=False). Dividend-related ex-date price moves remain in returns.
No data is fabricated, and the output is rejected if any required stock/day is
missing (including the next trading day after the last OFI session).

Recommended: source comparable daily bars from your licensed market-data
provider for final results, and audit corporate actions/price conventions.

Usage:
  pip install yfinance
  python scripts/lobster2/fetch_daily_ohlc_yahoo.py \
      --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
      --output team_results_regular/daily_prices_with_SPY.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def ofi_calendar(path: Path) -> tuple[list[str], list[str]]:
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    if cols[0] != "minute" or len(cols) < 2 or len(cols[1:]) != len(set(cols[1:])):
        raise ValueError("OFI file needs minute and unique ticker columns")
    stamps = pd.to_datetime(pd.read_csv(path, usecols=["minute"])["minute"], errors="raise")
    series = stamps.dt.strftime("%Y-%m-%d")
    counts = series.value_counts()
    bad = [(d, int(n)) for d, n in counts.items() if n != 78]
    if bad:
        raise ValueError(f"Only 78-bucket regular sessions allowed. Invalid days: {bad[:8]}")
    return sorted(series.unique().tolist()), [str(x).upper() for x in cols[1:]]


def validate_prices(prices: pd.DataFrame, days: list[str], stocks: list[str],
                    market: str = "SPY") -> dict:
    required = {"date", "ticker", "open", "close"}
    if not required.issubset(prices.columns):
        raise ValueError(f"OHLC CSV requires columns {sorted(required)}")
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    prices["ticker"] = prices["ticker"].astype(str).str.upper().str.strip()
    if prices.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate date+ticker found in price data")
    for col in ["open", "close"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
        if ((prices[col] <= 0) & prices[col].notna()).any():
            raise ValueError(f"Nonpositive {col} price")
    spy = prices.loc[(prices.ticker == market) &
                     prices.open.notna() & prices.close.notna(), "date"]
    spy_days = sorted(spy.unique().tolist())
    if not set(days).issubset(spy_days):
        raise ValueError("SPY daily prices missing OFI sessions: " +
                         ", ".join(sorted(set(days) - set(spy_days))))
    spy_next = dict(zip(spy_days, spy_days[1:]))
    if any(d not in spy_next for d in days):
        raise ValueError("Missing following SPY session for last OFI day")
    needed = sorted(set(days) | {spy_next[d] for d in days})
    # Require every stock and SPY across all *needed* dates, preventing
    # next-day selection from being affected by missing future outcomes.
    present = prices.set_index(["date", "ticker"])[["open", "close"]]
    missing = []
    for day in needed:
        for sym in [*stocks, market]:
            if (day, sym) not in present.index:
                missing.append((day, sym, "row"))
                continue
            r = present.loc[(day, sym)]
            for field in ["open", "close"]:
                if not np.isfinite(r[field]):
                    missing.append((day, sym, field))
    if missing:
        preview = ", ".join(f"{d} {s} {field}" for d, s, field in missing[:15])
        raise ValueError(f"{len(missing)} missing required daily OHLC values; "
                         f"first: {preview}")
    return {"ofi_sessions": len(days), "required_price_sessions": len(needed),
            "stock_tickers": len(stocks), "benchmark": market,
            "last_ofi_day": days[-1], "next_session_after_last": spy_next[days[-1]],
            "daily_prices_checked": len(needed) * (len(stocks) + 1)}


def download_yahoo(stocks: list[str], market: str, start: str, end: str,
                   batch_size: int) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Run 'python -m pip install yfinance' first") from exc
    tickers = list(dict.fromkeys([*stocks, market]))
    frames = []
    for offset in range(0, len(tickers), batch_size):
        batch = tickers[offset:offset + batch_size]
        print(f"Downloading {offset + 1}-{min(offset + batch_size,len(tickers))}/"
              f"{len(tickers)}: {' '.join(batch)}", flush=True)
        # group_by='ticker' + multi_level_index makes column access stable.
        data = yf.download(
            batch, start=start, end=end, interval="1d",
            group_by="ticker", multi_level_index=True, auto_adjust=False,
            prepost=False, threads=4, progress=False, timeout=25,
        )
        for sym in batch:
            if data is None or data.empty:
                print(f"WARNING: no daily rows returned for {sym}", flush=True)
                continue
            try:
                part = data[sym][["Open", "Close"]].copy()
            except (KeyError, TypeError):
                print(f"WARNING: missing Open/Close for {sym}", flush=True)
                continue
            part.columns = ["open", "close"]
            part["ticker"] = sym
            part["date"] = pd.to_datetime(part.index).strftime("%Y-%m-%d")
            part = part[["date", "ticker", "open", "close"]]
            frames.append(part.reset_index(drop=True))
    if not frames:
        raise RuntimeError("No OHLC returned by Yahoo; check internet and provider limits")
    return pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ofi", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    days, stocks = ofi_calendar(args.ofi)
    if args.benchmark in stocks:
        p.error("Benchmark SPY must not be in stock universe for this workflow")
    start = days[0]
    end = (datetime.strptime(days[-1], "%Y-%m-%d") + timedelta(days=10)).strftime("%Y-%m-%d")
    prices = download_yahoo(stocks, args.benchmark, start, end, args.batch_size)
    # Save incomplete data in private directory ONLY for debugging, never
    # silently promote it to a validated input for rolling experiments.
    try:
        quality = validate_prices(prices, days, stocks, args.benchmark)
    except ValueError:
        failed = args.output.with_name(args.output.stem + "_INCOMPLETE.csv")
        failed.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(failed, index=False)
        print(f"Coverage FAILED. Incomplete download saved for inspection: {failed}")
        raise
    required_dates = set(days)
    spy_dates = sorted(prices.loc[
        (prices["ticker"] == args.benchmark) & prices.open.notna() & prices.close.notna(),
        "date"].unique())
    successors = dict(zip(spy_dates, spy_dates[1:]))
    required_dates |= {successors[d] for d in days}
    final = prices[prices.date.isin(required_dates)].copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output, index=False)
    metadata = {
        **quality, "provider": "Yahoo Finance via yfinance",
        "historical_ohlc_convention": "auto_adjust=False; Yahoo split-adjusted historical daily bars; dividends NOT adjusted",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_ofi_path": str(args.ofi),
        "cautions": [
            "Exploratory source; reconcile with licensed daily OHLC before publication.",
            "Daily bars do not establish executable close-to-next-open markouts.",
            "Verify splits, dividends, timezone, and ticker identity."
        ]
    }
    meta = args.output.with_suffix(".metadata.json")
    meta.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"VALIDATED: {args.output} ({len(final)} ticker-days)")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
