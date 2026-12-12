"""Synthetic, market-data-free tests for meeting visualization and validations."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lobster2"))
from summarize_rolling_meeting import (
    load_and_verify, make_comparison, make_frequencies, grouped_bars,
    plot_legs, plot_topstocks, plot_cumulative, make_report,
)


class MeetingSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dirs = {}
        self.dates = pd.bdate_range("2025-07-07", periods=5).strftime("%Y-%m-%d")
        for method in ("svd", "market", "autoencoder"):
            p = self.root / method
            p.mkdir()
            self.dirs[method] = p
            metadata = {
                "ofi": "synthetic_ofi.csv", "prices": "synthetic_prices.csv",
                "benchmark": "SPY", "window": 3, "weights": "1,0.8,0.5",
                "last_hour_buckets": 12, "top": 5, "direction": "continuation",
            }
            (p / "run_metadata.json").write_text(json.dumps(metadata))
            summary = []
            daily = []
            selected = []
            for h in ("CLOP", "CLCL"):
                for sig in ("observed", "common", "residual"):
                    vals = []
                    topvals, botvals = [], []
                    for di, date in enumerate(self.dates):
                        s = 1 if sig != "common" else -1
                        top = .0002 + di*.0001 + (0 if sig == "observed" else
                                .0001 if method == "svd" else .00005)
                        bot = -.0002 + .00003 * di
                        if sig == "common":
                            top, bot = -top, -bot
                        pnl = top - bot
                        vals.append(pnl)
                        topvals.append(top)
                        botvals.append(bot)
                        daily.append({
                            "date": date, "horizon": h, "decomposition": method,
                            "signal": sig, "direction": "continuation",
                            "long_short_excess": pnl, "top5_mean_excess": top,
                            "bottom5_mean_excess": bot,
                            "selected_futures_available": True,
                        })
                        for side, ret in (("top", top), ("bottom", bot)):
                            for k in range(1, 6):
                                selected.append({
                                    "date": date, "horizon": h,
                                    "decomposition": method, "signal": sig,
                                    "direction": "continuation", "side": side,
                                    "rank": k, "ticker": f"S{k if side=='top' else k+5:02d}",
                                    "score": float(k), "realized_spy_excess": ret,
                                })
                    summary.append({
                        "horizon": h, "decomposition": method, "signal": sig,
                        "direction": "continuation", "days_complete": len(self.dates),
                        "gross_long_short_sharpe": 2.0 if sig != "common" else -1.0,
                        "cumulative_long_short_gross_bps": 10000 * sum(vals),
                        "mean_top5_spy_excess": np.mean(topvals),
                        "mean_bottom5_spy_excess": np.mean(botvals),
                        "mean_daily_rank_ic": .02,
                    })
            pd.DataFrame(summary).to_csv(p/"summary.csv", index=False)
            pd.DataFrame(daily).to_csv(p/"daily_portfolio.csv", index=False)
            pd.DataFrame(selected).to_csv(p/"top_bottom_picks.csv", index=False)

    def test_build_all_meeting_outputs(self):
        data, dates = load_and_verify(self.dirs)
        c = make_comparison(data)
        f = make_frequencies(data)
        self.assertEqual(len(c), 8)
        self.assertEqual(len(f[(f.method=="svd")&(f.side=="top")]), 5)
        output = self.root / "results"
        output.mkdir()
        grouped_bars(c, "gross_sharpe", "Test", "Sharpe",
                     output/"sharpe_comparison.png", len(dates))
        plot_legs(c, output/"spy_excess_legs.png", len(dates))
        plot_topstocks(f, output/"top_five_frequency.png", len(dates))
        plot_cumulative(data, output/"cumulative_markouts.png", len(dates))
        make_report(c, f, len(dates), output/"meeting_summary.md")
        for name in ("sharpe_comparison.png", "spy_excess_legs.png",
                     "top_five_frequency.png", "cumulative_markouts.png",
                     "meeting_summary.md"):
            self.assertGreater((output/name).stat().st_size, 100)

    def test_disallow_differing_input_price_sources(self):
        p = self.dirs["market"]/"run_metadata.json"
        m = json.loads(p.read_text())
        m["prices"] = "another_prices.csv"
        p.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            load_and_verify(self.dirs)

    def test_disallow_inconsistent_stock_level_returns(self):
        p = self.dirs["autoencoder"]/"top_bottom_picks.csv"
        df = pd.read_csv(p)
        df.loc[0, "realized_spy_excess"] = 1.0
        df.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "pick-level"):
            load_and_verify(self.dirs)

    def test_missing_future_outcomes_rejected(self):
        p = self.dirs["market"]/"daily_portfolio.csv"
        df = pd.read_csv(p)
        df.loc[0, "selected_futures_available"] = False
        df.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "missing outcomes"):
            load_and_verify(self.dirs)


if __name__ == "__main__":
    unittest.main()
