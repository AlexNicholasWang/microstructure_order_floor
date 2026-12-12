# MSF follow-up: rolling three-day OFI and SPY-adjusted return tests

This implements the four next-meeting requests: (1) future **stock minus SPY** returns, (2) weighted rolling **three-day** observed last-hour OFI, (3) alternate common-flow removal versus SVD, and (4) the **top five and bottom five** ranked signals.

## Data prerequisites

1. An *authorized* 5-minute wide OFI CSV: `minute,AAPL,MSFT,...`. It must contain **78 regular-session 5-minute buckets per day**, with timestamps **09:30, 09:35, ..., 15:55 Eastern**. Our available July 2025 example is `team_results_regular/ofi_per_depth_5min_stacked.csv`.
2. An independently sourced **daily** OHLC CSV with columns **date,ticker,open,close**. It MUST include **SPY** and all evaluated stock tickers for each forecast date and the following trading date. `date` must be ISO YYYY-MM-DD.

Example of required **format only, values below are fake and not market prices**:

~~~csv
date,ticker,open,close
2025-07-07,AAPL,100,101
2025-07-07,SPY,200,201
2025-07-08,AAPL,102,103
2025-07-08,SPY,202,203
~~~

The 80-stock July 2025 OFI universe in this repository **does not include SPY**. Its reconstructed 09:35 midpoint must **not** be silently passed off as the 09:30 open. Daily price data (including SPY) must be obtained separately. We have **not** verified such data is already present on lobster2. The 2024 study shown by the group is not the same dataset as our cached July 2025 panel; this script will only reproduce the 2024 study if you supply the actual 2024 OFI and price data.


### Optional: provision daily OHLC from Yahoo for exploratory runs

If the authorized lab does not already have a suitable daily-price feed, install the optional Yahoo Finance Python client and use the audited helper. **This is a provisional substitute, not independent reference-book validation**. The requested days include the **next market session after the final OFI date**.

~~~bash
python -m pip install yfinance
curl -fsSL "https://raw.githubusercontent.com/AlexNicholasWang/microstructure_order_floor/main/scripts/lobster2/fetch_daily_ohlc_yahoo.py" -o scripts/lobster2/fetch_daily_ohlc_yahoo.py
python scripts/lobster2/fetch_daily_ohlc_yahoo.py \
  --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
  --output team_results_regular/daily_prices_with_SPY.csv
~~~

If Yahoo is unreachable or any of the 81 symbols × required sessions are missing, the helper **does not create a validated output file**. It saves an `_INCOMPLETE.csv` diagnostic instead. Inspect errors and acquire a better source rather than filling prices with guesses. Yahoo `auto_adjust=False` is explicit; its historical daily OHLC are generally split-adjusted rather than raw as-traded prices, and dividend events may affect returns. Auditing and matching the laboratory's intended daily-price convention remain necessary.

### If the vendor omits a stock (e.g. delisted EA)

The optional Yahoo daily downloader is strict. A missing security causes it to save `daily_prices_with_SPY_INCOMPLETE.csv` and reject the complete-dataset filename. If only EA is missing, you can run a *clearly labeled 79-stock coverage sensitivity* without re-downloading, while preserving the original 80-stock panel:

~~~bash
curl -fsSL "https://raw.githubusercontent.com/AlexNicholasWang/microstructure_order_floor/main/scripts/lobster2/prepare_coverage_subset.py" -o scripts/lobster2/prepare_coverage_subset.py

python scripts/lobster2/prepare_coverage_subset.py \
  --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
  --prices team_results_regular/daily_prices_with_SPY_INCOMPLETE.csv \
  --exclude EA \
  --output-ofi team_results_regular/ofi_per_depth_79stocks_5min_stacked.csv \
  --output-prices team_results_regular/daily_prices_with_SPY_79stocks.csv
~~~

This check **rejects** any other missing stock-day OHLC, preserving causal evaluation. Use the two `79stocks` paths together in the rolling experiment; **never** pass one of them with an 80-stock price file or vice versa. Excluding a delisted security may introduce survivorship bias and must be prominently disclosed. Preferred final solution: obtain historical EA and SPY prices from a licensed provider to retain the entire original universe.

## What it does

For trading day t, collect full regular-session intraday OFI matrices for **t, t−1, t−2**, standardize per ticker using those three days **without future data**, and form the aligned 78×N weighted mean:

`A_t = (X_t + 0.8 X_{t-1} + 0.5 X_{t-2})/2.3`

This first creates one common 78×N surface. A decomposition is fit **as of the close of t**:

- `--method svd --rank 10`: (A=L+R) using top 10 singular-vector projections.
- `--method market`: remove a one-factor fit to equal-weight cross-stock OFI (not SVD).
- `--method autoencoder --rank 10`: exploratory nonlinear autoencoder with a bottleneck of 10, fit on only the recent three-day standardized history (requires scikit-learn).

Create **three scores** from the average last 12 buckets (15:00–16:00): **observed**, **common**, and **residual** OFI. Rank stocks as of t close and save top/bottom five per score. Forward-return evaluation is:

- **CLOP:** (\log(O_{i,t+1}/C_{i,t}) - \log(O_{SPY,t+1}/C_{SPY,t})).
- **CLCL:** (\log(C_{i,t+1}/C_{i,t}) - \log(C_{SPY,t+1}/C_{SPY,t})).

Save daily cross-sectional Spearman rank IC, mean SPY-excess returns for top and bottom five, and gross long-short markout (top − bottom). Slide by one trading day and repeat, without selecting stocks using future return availability.

**Terminology:** `--window 3` means three *trading days* of lookback, whereas `--rank 10` is the number of *common factors removed*. Do not call both quantities k.

## Run on lobster2

~~~bash
ssh alexwang770@lobster2.math.ucla.edu
cd ~/ofi-research
source ~/ofi-env/bin/activate
curl -fsSL https://raw.githubusercontent.com/AlexNicholasWang/microstructure_order_floor/main/scripts/lobster2/rolling_spy_excess.py -o scripts/lobster2/rolling_spy_excess.py

# Replace this with a real daily OHLC CSV (including SPY), not the reconstructed 09:35 midpoint:
PRICES=/path/to/daily_prices_with_SPY.csv

python scripts/lobster2/rolling_spy_excess.py \
  --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
  --prices "$PRICES" \
  --method svd --rank 10 --window 3 --weights 1,0.8,0.5 \
  --output team_results_regular/rolling_excess_svd

python scripts/lobster2/rolling_spy_excess.py \
  --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
  --prices "$PRICES" \
  --method market --window 3 --weights 1,0.8,0.5 \
  --output team_results_regular/rolling_excess_market

# Optional nonlinear alternative (can take longer):
python scripts/lobster2/rolling_spy_excess.py \
  --ofi team_results_regular/ofi_per_depth_5min_stacked.csv \
  --prices "$PRICES" \
  --method autoencoder --rank 10 --window 3 --weights 1,0.8,0.5 \
  --output team_results_regular/rolling_excess_autoencoder
~~~

Outputs per method:
- `summary.csv`: daily rank IC means, excess top/bottom-five markouts, gross long-short Sharpe.
- `daily_portfolio.csv`: every forecast-date statistic; `next_date` ensures true next-session alignment.
- `top_bottom_picks.csv`: the top/bottom five tickers and realized subsequent excess returns for each date.
- `daily_factor_diagnostics.csv`: valid tickers, imputation count, explained energy (SVD), etc.
- `cumulative_excess_markouts.png`: group-meeting visual, gross only.
- `run_metadata.json`: exact command settings and caveats.

These output files stay under the repo's git-ignored `team_results_regular/`. Do **not** upload proprietary market-data derivatives without permission.

## Important limitations

- End-of-day flow is known **at/after 16:00**, whereas a theoretical close entry would need information before the closing auction. So close→next open / close→next close scores are **post-close hypothetical markouts**, not verified executable trading PnL.
- These are **untrained rank scores**, not a return regression and not the same as the team's prior 2024 1,000-stock strategy. A quantitative forecast regression and transaction-cost-aware backtest are separate follow-ups.
- SPY-excess return is a **simple one-to-one market subtraction**, not a beta-neutral or sector-neutral return.
- Signal direction defaults to **continuation** (buy top scores). To study reversal as a separate predeclared specification, use `--direction reversal`; do not choose the sign after looking at realized outcomes.
- Top/bottom-five mean excess return is diagnostic. SPY subtraction cancels algebraically in a dollar-neutral top-minus-bottom spread; still report SPY-adjusted legs as requested.
- Do not interpret annualized Sharpe based on a handful of test days as a statistically established effect. Handle stock/day dependencies and data errors before deployment.



## Complete all four December follow-up experiments on lobster2

A one-command runner now handles the three matched decompositions
(SVD, equal-weight market-flow residual, bottleneck autoencoder), the
weighted three-day observed last-hour OFI, market-excess CLOP/CLCL returns,
and top-five/bottom-five ranking diagnostics.

~~~bash
cd ~/ofi-research
source ~/ofi-env/bin/activate
curl -fsSL "https://raw.githubusercontent.com/AlexNicholasWang/microstructure_order_floor/main/scripts/lobster2/run_complete_meeting_followup.sh" -o scripts/lobster2/run_complete_meeting_followup.sh
bash scripts/lobster2/run_complete_meeting_followup.sh
~~~

Requires the validated 79-stock OFI and stock-plus-SPY daily OHLC subset.
The runner downloads the latest Python analysis scripts, reruns all three
methods with identical inputs and settings, verifies the daily summaries
against individual stock-level markouts, and generates the following private
files under team_results_regular/meeting_followup_79/meeting_figures/:

- meeting_summary.md: summary of model comparison, top-five stocks and caveats.
- comparisons.csv: all gross Sharpe, cumulative bps and standalone top/bottom SPY excess.
- top_five_review.csv: five most commonly selected stocks for each decomposition.
- top_five_frequency.csv: all selected stock frequencies and realized excess markouts.
- sharpe_comparison.png: observed and three residual strategies.
- spy_excess_legs.png: top-five and bottom-five SPY excess returns separately.
- top_five_frequency.png: stock-selection frequency charts.
- cumulative_markouts.png: gross hypothetical cumulative paths.

It also saves team_results_regular/msf_rolling_79_private_handoff.tar.gz
for authorized internal collaboration. **Do not publish derived market-data
figures or stock-level selections in the public GitHub repository.**

The four research-meeting requests are IMPLEMENTED for the available July
2025 data. This is not validated trading alpha: only 17 evaluation dates,
exclusion of EA because Yahoo no longer serves its prices, provisional
historical daily price conventions, unvalidated message-derived OFI, no
transaction costs, and an unexecutable same-close fill assumption.
SPY subtraction makes each long and short leg a market-excess-return
measurement, but SPY cancels in the top-minus-bottom difference.
