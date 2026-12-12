#!/usr/bin/env python3
"""Walk-forward 3-day OFI decomposition and SPY-excess return diagnostics.

Inputs:
  --ofi: 5-minute wide OFI panel as produced by this repo:
         minute,AAPL,MSFT,... (78 rows per full trading day)
  --prices: DAILY OHLC long CSV:
         date,ticker,open,close
         Must include SPY on each evaluation date and the following session.
         Open and close must be independently sourced REAL regular-session
         prices; 09:35 reconstructed midquotes are NOT daily opening prices.

For each forecast day t:
  - Standardize tickers using days (t-W+1)..t, past through current close.
  - Weighted-average the aligned 78 x N intraday OFI matrices, newest first.
  - Decompose the average via SVD (rank r) or market-flow regression.
  - Sum each component in 15:00..16:00 (12 x 5-minute buckets).
  - Rank stocks as of day-t close; select top / bottom five for inspection.
  - Evaluate close->next open or close->next close minus matching SPY return.
  - Export per-day ranks, excess returns, IC, cumulative gross markouts.
  - Slide forecast date by one trading session and repeat.

IMPORTANT: Full last-hour OFI is only known at/after the close. A day-t
close-entry fill is NOT shown to be executable here. All "PnL" numbers
are hypothetical gross markouts, without spreads, costs, borrow or fees.
Quote quality has not been independently verified. No future returns
are used in the signal itself. Do not publish licensed-data derivatives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_ofi_panel(path: Path, n_buckets: int = 78):
    df = pd.read_csv(path)
    if df.columns[0] != "minute" or df.columns[1:].duplicated().any():
        raise ValueError("Expected minute followed by unique stock-ticker columns")
    symbols = list(df.columns[1:])
    if len(symbols) < 10:
        raise ValueError("Need at least ten stock tickers for top/bottom five")
    times = pd.to_datetime(df["minute"], errors="raise")
    if times.duplicated().any():
        raise ValueError("Duplicate five-minute timestamps")
    df = df.assign(_time=times).sort_values("_time").reset_index(drop=True)
    daily = []
    dates = []
    expected_times = [(pd.Timestamp("2000-01-01 09:30") +
                       pd.Timedelta(minutes=5 * i)).strftime("%H:%M")
                      for i in range(n_buckets)]
    for day, g in df.groupby(df["_time"].dt.strftime("%Y-%m-%d"), sort=True):
        clocks = g["_time"].dt.strftime("%H:%M").tolist()
        if clocks != expected_times:
            raise ValueError(f"{day}: expected {n_buckets} full-session 5-minute buckets "
                             "from 09:30 to 15:55 ET, in chronological order")
        daily.append(g[symbols].to_numpy(dtype=float))
        dates.append(day)
    return dates, symbols, np.stack(daily)


def load_prices(path: Path, market: str):
    df = pd.read_csv(path, dtype={"ticker": str})
    required = {"date", "ticker", "open", "close"}
    if not required.issubset(df.columns):
        raise ValueError(f"Price CSV requires {sorted(required)} columns")
    df["date"] = pd.to_datetime(df["date"], errors="raise").dt.strftime("%Y-%m-%d")
    df["ticker"] = df["ticker"].str.strip().str.upper()
    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate ticker/day in price CSV")
    for field in ("open", "close"):
        df[field] = pd.to_numeric(df[field], errors="coerce")
        if ((df[field] <= 0) & df[field].notna()).any():
            raise ValueError(f"Nonpositive {field} price")
    op = df.pivot(index="date", columns="ticker", values="open").sort_index()
    cl = df.pivot(index="date", columns="ticker", values="close").sort_index()
    if market not in cl or market not in op:
        raise ValueError(f"Market benchmark {market} missing from price CSV")
    return op, cl


def weighted_window(history: np.ndarray, newest_weights: np.ndarray):
    """history: oldest..newest, shape (W, 78, N); ignore all-NaN stocks."""
    mu = np.nanmean(history, axis=(0, 1))
    sd = np.nanstd(history, axis=(0, 1), ddof=1)
    valid_stock = np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-10)
    if valid_stock.sum() < 10:
        raise ValueError("Not enough stocks with nonzero historical OFI variation")
    z = np.full_like(history, np.nan, dtype=float)
    z[:, :, valid_stock] = (
        (history[:, :, valid_stock] - mu[valid_stock]) / sd[valid_stock]
    )
    # Missing OFI buckets (e.g. zero-volume normalized OFI): mean-impute
    # in standardized coordinates; report the number imputed in diagnostics.
    imputed = int(np.isnan(z[:, :, valid_stock]).sum())
    z = np.where(np.isfinite(z), z, 0.0)
    chronological_weights = newest_weights[::-1] / newest_weights.sum()
    avg = np.tensordot(chronological_weights, z, axes=(0, 0))
    avg[:, ~valid_stock] = np.nan
    return avg, valid_stock, imputed, z


def split_flow(avg: np.ndarray, method: str, rank: int, training: np.ndarray | None = None):
    good = np.isfinite(avg).all(axis=0)
    X = avg[:, good]
    if method == "svd":
        if rank >= min(X.shape):
            raise ValueError(f"SVD rank must be less than min{X.shape}")
        _, spectrum, vt = np.linalg.svd(X, full_matrices=False)
        v = vt[:rank]
        common = (X @ v.T) @ v
        metadata = {"rank": rank,
                    "fraction_average_energy_explained":
                    float((spectrum[:rank] ** 2).sum() / (spectrum ** 2).sum())
                    if (spectrum ** 2).sum() else None}
    elif method == "autoencoder":
        # Nonlinear bottleneck alternative: train a small reconstruction model
        # using only the current/past W trading sessions (known by t close).
        # This is exploratory and NOT a validated market-factor model.
        from sklearn.neural_network import MLPRegressor
        if rank >= X.shape[1]:
            raise ValueError("Autoencoder bottleneck must be smaller than ticker count")
        # Caller supplies standardized W-session history to fit, not labels.
        if training is None:
            raise ValueError("Autoencoder requires rolling train-session history")
        training = training[:, good]
        model = MLPRegressor(hidden_layer_sizes=(rank,), activation="tanh",
                             solver="adam", alpha=0.001, random_state=17,
                             max_iter=300, early_stopping=True,
                             n_iter_no_change=20)
        model.fit(training, training)
        common = model.predict(X)
        metadata = {"bottleneck": rank, "training_samples": len(training),
                    "iterations": int(model.n_iter_), "loss": float(model.loss_),
                    "nonlinear_common_proxy": True}
    elif method == "market":
        # Simple alternative to SVD: regress each stock's intraday flow
        # on the contemporaneous equal-weight market-wide flow series.
        m = X.mean(axis=1)
        denominator = float(m @ m)
        b = (m @ X) / denominator if denominator > 1e-14 else np.zeros(X.shape[1])
        common = np.outer(m, b)
        metadata = {"factor": "equal_weight_cross_sectional_flow"}
    else:
        raise ValueError(f"Unknown method: {method}")
    low = np.full_like(avg, np.nan)
    resid = np.full_like(avg, np.nan)
    low[:, good] = common
    resid[:, good] = X - common
    return {"observed": avg, "common": low, "residual": resid}, metadata


def markout_returns(date: str, next_date: str, tickers: list[str],
                    op: pd.DataFrame, cl: pd.DataFrame,
                    market: str):
    if date not in cl.index or next_date not in cl.index or next_date not in op.index:
        raise ValueError(f"Missing OHLC on {date} or {next_date}")
    p0 = cl.loc[date].reindex(tickers)
    next_open = op.loc[next_date].reindex(tickers)
    next_close = cl.loc[next_date].reindex(tickers)
    spy_close = float(cl.loc[date, market])
    spy_next_open = float(op.loc[next_date, market])
    spy_next_close = float(cl.loc[next_date, market])
    if not all(np.isfinite([spy_close, spy_next_open, spy_next_close])):
        raise ValueError(f"Missing {market} benchmark quotes for {date}->{next_date}")
    excess = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        excess["CLOP"] = (np.log(next_open / p0) -
                          np.log(spy_next_open / spy_close))
        excess["CLCL"] = (np.log(next_close / p0) -
                          np.log(spy_next_close / spy_close))
    return excess


def daily_rank_stats(date: str, horizon: str, method: str,
                     signal: str, scores: pd.Series, excess: pd.Series,
                     available_today: pd.Series, top_n: int,
                     direction: str):
    # Eligibility is based only on information known by t close.
    eligible = scores.notna() & available_today.notna() & (available_today > 0)
    rank_scores = scores[eligible]
    if direction == "reversal":
        rank_scores = -rank_scores
    if len(rank_scores) < 2 * top_n:
        return None, []
    ranked = rank_scores.sort_values(ascending=False, kind="mergesort")
    top = ranked.index[:top_n].tolist()
    bottom = ranked.index[-top_n:].tolist()
    # No next-day survivor selection: if selected stock lacks return,
    # mark this day's portfolio outcome as missing.
    top_ret = excess.reindex(top)
    bot_ret = excess.reindex(bottom)
    complete = bool(np.isfinite(top_ret).all() and np.isfinite(bot_ret).all())
    all_actual = excess.reindex(ranked.index)
    ic_valid = np.isfinite(all_actual)
    # Spearman = Pearson correlation of midranks, requiring only pandas/numpy.
    a, b = ranked[ic_valid].rank(), all_actual[ic_valid].rank()
    ic = (float(a.corr(b)) if len(a) >= 5 and a.nunique() > 1
          and b.nunique() > 1 else np.nan)
    row = {"date": date, "horizon": horizon, "decomposition": method,
           "signal": signal, "direction": direction,
           "rank_ic_excess": ic, "universe_size": len(ranked),
           "future_return_coverage": int(ic_valid.sum()),
           "top5_mean_excess": float(top_ret.mean()) if complete else np.nan,
           "bottom5_mean_excess": float(bot_ret.mean()) if complete else np.nan,
           "long_short_excess": float(top_ret.mean() - bot_ret.mean())
                               if complete else np.nan,
           "selected_futures_available": complete}
    chosen = []
    for side, names in (("top", top), ("bottom", bottom)):
        for j, ticker in enumerate(names, start=1):
            chosen.append({"date": date, "horizon": horizon,
                           "decomposition": method, "signal": signal,
                           "direction": direction, "side": side, "rank": j,
                           "ticker": ticker, "score": float(rank_scores[ticker]),
                           "realized_spy_excess": float(excess[ticker])
                           if np.isfinite(excess.get(ticker, np.nan)) else np.nan})
    return row, chosen


def annualized_sharpe(returns):
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(252) * x.mean() / x.std(ddof=1)) if (
        len(x) >= 5 and x.std(ddof=1) > 0) else np.nan


def run(args):
    dates, tickers, panel = load_ofi_panel(Path(args.ofi))
    if args.benchmark in tickers:
        raise ValueError("SPY must be benchmark-only: remove it from OFI universe "
                         "to avoid benchmark contamination of common-flow factors")
    op, cl = load_prices(Path(args.prices), args.benchmark)
    # Avoid using "next available OFI date" to define the next session:
    # derive next session from the explicit SPY price calendar instead.
    spy_days = sorted(set(cl.index[cl[args.benchmark].notna()]) &
                      set(op.index[op[args.benchmark].notna()]))
    next_spy_day = {a: b for a, b in zip(spy_days[:-1], spy_days[1:])}
    if args.window < 2 or len(dates) < args.window:
        raise ValueError("Need at least window=2 and enough OFI days")
    if args.top < 1 or len(tickers) < 2 * args.top:
        raise ValueError("Need at least 2 * top stocks")
    weights = np.asarray([float(x) for x in args.weights.split(",")], dtype=float)
    if len(weights) != args.window or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("--weights needs W nonnegative newest-to-oldest numbers with positive sum")
    if args.last_hour_buckets < 1 or args.last_hour_buckets > panel.shape[1]:
        raise ValueError("Invalid last-hour bucket count")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    observations, selected, daily_diagnostics = [], [], []
    for di in range(args.window - 1, len(dates)):
        d = dates[di]
        if d not in next_spy_day:
            continue
        successor = next_spy_day[d]
        avg, good, imputed, history = weighted_window(panel[di - args.window + 1:di + 1], weights)
        components, info = split_flow(avg, args.method, args.rank,
                                      training=history.reshape(-1, len(tickers)))
        ret = markout_returns(d, successor, tickers, op, cl, args.benchmark)
        t_close = cl.loc[d].reindex(tickers)
        daily_diagnostics.append({"date": d, "next_date": successor,
                                  "stocks_with_variance": int(good.sum()),
                                  "imputed_normalized_values": imputed,
                                  **info})
        for name, mat in components.items():
            scores = pd.Series(np.nansum(mat[-args.last_hour_buckets:], axis=0),
                               index=tickers, dtype=float)
            scores.iloc[~good] = np.nan
            for horizon in ("CLOP", "CLCL"):
                row, picks = daily_rank_stats(d, horizon, args.method, name,
                                               scores, ret[horizon], t_close,
                                               args.top, args.direction)
                if row:
                    row["next_date"] = successor
                    observations.append(row)
                    selected.extend(picks)
    if not observations:
        raise RuntimeError("No evaluable dates. Ensure daily OHLC data contain SPY and "
                           "all needed dates, including one session AFTER last OFI date.")
    daily = pd.DataFrame(observations)
    daily.to_csv(out / "daily_portfolio.csv", index=False)
    pd.DataFrame(selected).to_csv(out / "top_bottom_picks.csv", index=False)
    pd.DataFrame(daily_diagnostics).to_csv(out / "daily_factor_diagnostics.csv", index=False)

    summary = []
    for (horizon, signal), g in daily.groupby(["horizon", "signal"], sort=True):
        x = g["long_short_excess"].dropna()
        summary.append({
            "horizon": horizon, "decomposition": args.method, "signal": signal,
            "direction": args.direction,
            "days_available": int(len(g)), "days_complete": int(len(x)),
            "mean_daily_rank_ic": float(g["rank_ic_excess"].mean()),
            "mean_top5_spy_excess": float(g["top5_mean_excess"].mean()),
            "mean_bottom5_spy_excess": float(g["bottom5_mean_excess"].mean()),
            "mean_daily_long_short": float(x.mean()) if len(x) else np.nan,
            "gross_long_short_sharpe": annualized_sharpe(x),
            "cumulative_long_short_gross_bps": float(10000 * x.sum()),
        })
    results = pd.DataFrame(summary)
    results.to_csv(out / "summary.csv", index=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update({"evaluation_scope": "market-excess markouts at hypothetical day-t close; no costs",
                     "SPY_adjustment": "stock log return minus same-horizon SPY log return",
                     "input_provenance": "OFI derived from message-based provisional order books; OHLC externally supplied",
                     "warning": "Full last-hour flow is not necessarily known before an executable close price; "
                                "portfolio 'PnL' is a gross diagnostic, not a deployable backtest."})
    (out / "run_metadata.json").write_text(json.dumps(settings, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, horizon in zip(axes, ("CLOP", "CLCL")):
        for name, g in daily[daily.horizon == horizon].groupby("signal"):
            g = g.sort_values("date")
            # No charted line if return coverage incomplete; gaps are explicit.
            ret = g["long_short_excess"]
            cumulative = ret.fillna(0).cumsum() * 10000
            # Missing selected-stock returns produce a visible break, rather
            # than treating that session as a true zero-gain trading day.
            cumulative[ret.isna()] = np.nan
            ax.plot(pd.to_datetime(g.date), cumulative, label=name)
        ax.set_title(f"{horizon} gross long-short (not executable)")
        ax.set_ylabel("Cumulative gross markout, bps")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cumulative_excess_markouts.png", dpi=180)
    plt.close(fig)
    print(f"Created {out}:")
    print(results.to_string(index=False))
    print("Note: figures are gross markouts; the close-entry assumption needs execution validation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ofi", required=True, help="Wide 5-minute panel; minute + stock columns")
    parser.add_argument("--prices", required=True, help="Long daily OHLC; date,ticker,open,close, including SPY")
    parser.add_argument("--output", default="team_results_regular/rolling_excess")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--weights", default="1,0.8,0.5",
                        help="Newest-to-oldest day weights; W numbers")
    parser.add_argument("--method", choices=["svd", "market", "autoencoder"], default="svd")
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--last-hour-buckets", type=int, default=12)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--direction", choices=["continuation", "reversal"],
                        default="continuation")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
