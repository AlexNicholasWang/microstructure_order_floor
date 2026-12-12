"""Synthetic, license-free tests for rolling SPY-excess OFI experiments."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lobster2"))

from rolling_spy_excess import (
    load_ofi_panel, load_prices, weighted_window, split_flow,
    markout_returns, daily_rank_stats, run,
)


class RollingExcessTests(unittest.TestCase):
    def test_market_excess_return_subtracts_correct_spy_horizon(self):
        rows = [
            {"date": "2025-07-07", "ticker": "SPY", "open": 100, "close": 100},
            {"date": "2025-07-08", "ticker": "SPY", "open": 101, "close": 102},
            {"date": "2025-07-07", "ticker": "AAA", "open": 100, "close": 100},
            {"date": "2025-07-08", "ticker": "AAA", "open": 104, "close": 106},
        ]
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "prices.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            op, cl = load_prices(path, "SPY")
            result = markout_returns("2025-07-07", "2025-07-08", ["AAA"],
                                     op, cl, "SPY")
            self.assertAlmostEqual(result["CLOP"]["AAA"], np.log(104/101))
            self.assertAlmostEqual(result["CLCL"]["AAA"], np.log(106/102))

    def test_svd_and_market_residual_add_up(self):
        rng = np.random.default_rng(22)
        hist = rng.normal(size=(3, 78, 16))
        avg, good, missing, z = weighted_window(hist, np.array([1, .8, .5]))
        self.assertEqual(z.shape, hist.shape)
        self.assertEqual(missing, 0)
        self.assertEqual(good.sum(), 16)
        self.assertAlmostEqual(
            avg[0, 0], (z[2, 0, 0]+.8*z[1, 0, 0]+.5*z[0, 0, 0]) / 2.3)
        for method in ("svd", "market", "autoencoder"):
            parts, info = split_flow(avg, method, 3, training=z.reshape(-1, 16))
            np.testing.assert_allclose(parts["observed"],
                                       parts["common"]+parts["residual"],
                                       rtol=1e-10, atol=1e-10)
            self.assertTrue(np.isfinite(parts["residual"]).all())

    def test_future_missing_does_not_change_top_selection(self):
        scores = pd.Series({f"T{i}": float(i) for i in range(12)})
        later = pd.Series({f"T{i}": float(i)/1000 for i in range(12)})
        later["T11"] = np.nan
        known_close = pd.Series({f"T{i}": 100.0 for i in range(12)})
        record, picks = daily_rank_stats(
            "2025-07-07", "CLOP", "svd", "residual",
            scores, later, known_close, 5, "continuation")
        self.assertEqual(picks[0]["ticker"], "T11")  # chosen regardless of future availability
        self.assertFalse(record["selected_futures_available"])
        self.assertTrue(np.isnan(record["long_short_excess"]))

    def test_reject_truncated_session(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "ofi.csv"
            pd.DataFrame({"minute": ["2025-07-07 09:30"],
                          **{f"T{i}": [1] for i in range(12)}}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_ofi_panel(path)

    def test_end_to_end_with_external_spy(self):
        rng = np.random.default_rng(12)
        days = pd.bdate_range("2025-07-07", periods=6).strftime("%Y-%m-%d").tolist()
        stocks = [f"T{i:02d}" for i in range(12)]
        records = []
        prices = []
        for di, day in enumerate(days):
            for interval in range(78):
                record = {"minute": f"{day} {(pd.Timestamp('2000-01-01 09:30') + pd.Timedelta(minutes=5*interval)).strftime('%H:%M')}"}
                record.update({s: float(v) for s, v in zip(stocks, rng.normal(size=len(stocks)))})
                records.append(record)
            for si, ticker in enumerate(stocks + ["SPY"]):
                price = 100*(1.005**di) * (1 + .001*si*di)
                prices.append({"date": day, "ticker": ticker, "open": price*.998, "close": price})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ofi = root/"ofi.csv"
            daily = root/"prices.csv"
            out = root/"out"
            pd.DataFrame(records).to_csv(ofi, index=False)
            pd.DataFrame(prices).to_csv(daily, index=False)
            args = argparse.Namespace(ofi=str(ofi), prices=str(daily),
                                      output=str(out), benchmark="SPY",
                                      window=3, weights="1,0.8,0.5",
                                      method="svd", rank=3, last_hour_buckets=12,
                                      top=5, direction="continuation")
            run(args)
            result = pd.read_csv(out/"daily_portfolio.csv")
            self.assertEqual(len(result), 3*3*2)  # t=day3/4/5, 3 components, 2 horizons
            self.assertEqual(result["selected_futures_available"].sum(), len(result))
            self.assertTrue((out/"cumulative_excess_markouts.png").is_file())
            self.assertTrue((out/"summary.csv").is_file())
            self.assertEqual(len(pd.read_csv(out/"top_bottom_picks.csv")), len(result)*10)
            args.method = "market"
            args.output = str(root/"market")
            run(args)
            self.assertTrue((root/"market"/"summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
