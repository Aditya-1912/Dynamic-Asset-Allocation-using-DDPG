import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from portfolio.analysis import (
    RESULTS, RETURN, TARGETS, drawdowns, metrics, period_returns, read_curve, replay, slice_year,
)
from portfolio.verify import verify_zip


class Calculations(unittest.TestCase):
    def test_initial_peak_counts(self):
        curve = pd.DataFrame({"P": [100, 80, 90]})
        self.assertAlmostEqual(drawdowns(curve).min().iloc[0], -.2)
        self.assertAlmostEqual(metrics(curve).iloc[0]["Max drawdown (%)"], -20)

    def test_zero_risk(self):
        self.assertTrue(np.isnan(metrics(pd.DataFrame({"P": [1, 1, 1]})).iloc[0].Sharpe))

    def test_bad_data(self):
        for values in ([1, 0, 3], [1, np.inf, 1], [1, np.nan, 1], [1, 2]):
            with self.assertRaises(ValueError):
                metrics(pd.DataFrame({"P": values}))

    def test_year_boundary(self):
        g = read_curve()
        for year, expected in zip([2024, 2025, 2026], [16.958, 3.808, -11.936]):
            calc = metrics(slice_year(g, year)).loc["PPO", RETURN]
            self.assertAlmostEqual(calc, period_returns(g).loc[year, "PPO"])
            self.assertAlmostEqual(calc, expected, delta=.001)
        with self.assertRaises(ValueError):
            slice_year(g, 2023)

    def test_calendar(self):
        for fold, n in [("validation_1", 5), ("validation_2", 5), ("historical", 6)]:
            self.assertEqual(read_curve(window=fold).shape[1], n)
        with self.assertRaises(ValueError):
            read_curve(window="future")


class Accounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = pd.read_csv(RESULTS/"adjusted_prices.csv", index_col=0, parse_dates=True)
        orders = pd.read_csv(RESULTS/"execution_log.csv",
                             parse_dates=["signal_date", "execution_date", "end_date"])
        cls.orders = orders.query("strategy == 'PPO' and window == 'historical' and seed == 'combined'")

    def test_first_order(self):
        nav, traded, paid, before = replay(self.prices, self.orders.iloc[:1], .001, .3)
        np.testing.assert_allclose(before, 0)
        self.assertAlmostEqual(traded[0], 1)
        self.assertAlmostEqual(paid[0], .001)
        self.assertAlmostEqual(nav.iloc[-1], .994918, delta=1e-6)

    def test_costs(self):
        for fee, expected in [(0, 8.41848), (.001, 6.92062), (.0025, 4.71195)]:
            path = replay(self.prices, self.orders, fee, .3)[0]
            self.assertAlmostEqual(100*(path.iloc[-1]-1), expected, places=4)

    def test_corrupt_signal(self):
        bad = self.orders.copy()
        bad["signal_date"] = bad.execution_date
        with self.assertRaisesRegex(ValueError, "dates"):
            replay(self.prices, bad, .001)

    def test_caps(self):
        bad = self.orders.copy()
        bad[TARGETS] = [.31, .19, .20, .15, .15]
        with self.assertRaisesRegex(ValueError, "cap"):
            replay(self.prices, bad, .001, .30)

    def test_corrupt_archive(self):
        with TemporaryDirectory() as folder:
            bad = Path(folder)/"empty.zip"
            with ZipFile(bad, "w") as z:
                z.writestr("SHA256SUMS", "")
                z.writestr("extra", "unexpected")
            with self.assertRaisesRegex(ValueError, "Unexpected archive members"):
                verify_zip(bad)

    def test_all_records(self):
        verify_zip(RESULTS/"weekly_allocation_results.zip", archived=True)
