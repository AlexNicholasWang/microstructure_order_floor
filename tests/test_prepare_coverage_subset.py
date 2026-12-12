"""Offline checks for explicit excluded-ticker OFI/OHLC coverage handling."""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lobster2"))
from prepare_coverage_subset import make_subset


class CoverageSubsetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.ofi = root / "raw_ofi.csv"
        self.prices = root / "incomplete.csv"
        self.oo = root / "filtered_ofi.csv"
        self.op = root / "filtered_prices.csv"
        self.stocks = [f"S{i:02d}" for i in range(11)] + ["EA"]
        self.days = ["2025-07-07", "2025-07-08", "2025-07-09", "2025-07-10"]
        timestamps = [f"{day} {(pd.Timestamp('2000-01-01 09:30') + pd.Timedelta(minutes=5*b)).strftime('%H:%M')}"
                      for day in self.days[:3] for b in range(78)]
        frame = pd.DataFrame({"minute": timestamps, **{s: [float(i+1)] * len(timestamps)
                                                      for i, s in enumerate(self.stocks)}})
        frame.to_csv(self.ofi, index=False)
        rows = [
            {"date": day, "ticker": sym, "open": 100, "close": 101}
            for day in self.days for sym in self.stocks + ["SPY"] if sym != "EA"
        ]
        pd.DataFrame(rows).to_csv(self.prices, index=False)

    def test_explicit_exclusion_promotes_only_complete_coverage(self):
        r = make_subset(self.ofi, self.prices, ["EA"], self.oo, self.op)
        self.assertEqual(r["retained_stock_count"], 11)
        self.assertEqual(r["next_session_after_last"], self.days[-1])
        self.assertEqual(len(pd.read_csv(self.oo).columns), 12)
        self.assertEqual(len(pd.read_csv(self.op)), 4 * 12)
        self.assertEqual(len(pd.read_csv(self.ofi).columns), 13)

    def test_failure_without_exclusion_does_not_write_outputs(self):
        with self.assertRaisesRegex(ValueError, "missing required daily OHLC"):
            make_subset(self.ofi, self.prices, ["S00"], self.oo, self.op)
        self.assertFalse(self.oo.exists())
        self.assertFalse(self.op.exists())


if __name__ == "__main__":
    unittest.main()
