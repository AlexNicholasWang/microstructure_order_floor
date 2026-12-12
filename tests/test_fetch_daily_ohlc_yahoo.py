"""Offline checks for Yahoo OHLC validation (does not call Yahoo)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lobster2"))
from fetch_daily_ohlc_yahoo import ofi_calendar, validate_prices


class PriceDataValidationTests(unittest.TestCase):
    def setUp(self):
        self.days = ["2025-07-29", "2025-07-30", "2025-07-31"]
        self.stocks = ["AAPL", "MSFT"]
        self.price_days = self.days + ["2025-08-01"]
        self.rows = [
            {"date": day, "ticker": sym, "open": 100.0, "close": 101.0}
            for day in self.price_days for sym in [*self.stocks, "SPY"]
        ]

    def test_validates_next_session_after_last_ofi(self):
        info = validate_prices(pd.DataFrame(self.rows), self.days, self.stocks)
        self.assertEqual(info["ofi_sessions"], 3)
        self.assertEqual(info["next_session_after_last"], "2025-08-01")
        self.assertEqual(info["daily_prices_checked"], 12)

    def test_missing_spy_and_nextday_stock_hard_fail(self):
        data = pd.DataFrame(self.rows)
        with self.assertRaisesRegex(ValueError, "SPY daily prices missing"):
            validate_prices(data.loc[~((data.date == self.days[1]) &
                                       (data.ticker == "SPY"))], self.days, self.stocks)
        with self.assertRaisesRegex(ValueError, "missing required daily OHLC"):
            validate_prices(data.loc[~((data.date == "2025-08-01") &
                                       (data.ticker == "MSFT"))], self.days, self.stocks)

    def test_nonpositive_prices_and_duplicates_hard_fail(self):
        data = pd.DataFrame(self.rows)
        duplicate = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_prices(duplicate, self.days, self.stocks)
        data.loc[0, "open"] = -5
        with self.assertRaisesRegex(ValueError, "Nonpositive"):
            validate_prices(data, self.days, self.stocks)

    def test_calendar_from_78_bucket_panel(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "ofi.csv"
            d = self.days
            stamps = [str(pd.Timestamp(day) + pd.Timedelta(hours=9, minutes=30) +
                          pd.Timedelta(minutes=5*i))
                      for day in d for i in range(78)]
            pd.DataFrame({"minute": stamps, "AAPL": np.zeros(len(stamps)),
                          "MSFT": np.ones(len(stamps))}).to_csv(out, index=False)
            dates, stocks = ofi_calendar(out)
            self.assertEqual(dates, d)
            self.assertEqual(stocks, self.stocks)


if __name__ == "__main__":
    unittest.main()
