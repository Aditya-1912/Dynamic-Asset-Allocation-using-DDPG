import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.analysis import (
    RESULTS, drawdowns, metrics, period_returns, read_study, worst_drawdown,
)
from portfolio.verify import verify_saved_run


class Calculations(unittest.TestCase):
    def test_peak_and_recovery(self):
        s = pd.Series([100, 110, 110, 88, 109, 111])
        self.assertAlmostEqual(drawdowns(s).min(), -0.20)
        self.assertEqual(worst_drawdown(s), (2, 3, 5))

    def test_initial_peak_counts(self):
        frame = pd.DataFrame({"sample": [10, 8, 9]})
        self.assertAlmostEqual(metrics(frame).iloc[0, 3], -20)
        self.assertEqual(worst_drawdown(frame["sample"]), (0, 1, None))

    def test_zero_risk(self):
        self.assertTrue(np.isnan(metrics(pd.DataFrame({"a": [1, 1, 1]})).iloc[0, 2]))

    def test_year_boundary(self):
        levels = pd.DataFrame({"a": [1, 1.5, 1.2]},
                              index=pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-02"]))
        np.testing.assert_allclose(period_returns(levels)["a"], [50, -20])

    def test_bad_levels(self):
        for values in ([1, 2], [1, 0, 2], [1, np.nan, 1]):
            with self.assertRaises(ValueError):
                metrics(pd.DataFrame({"x": values}))


class Evidence(unittest.TestCase):
    def test_bundle(self):
        self.assertGreaterEqual(verify_saved_run(read_study()), 27)

    def test_compounding(self):
        study = read_study()
        np.testing.assert_allclose((study.returns + 1).cumprod(), study.growth.iloc[1:])

    def test_result_and_valley(self):
        study = read_study()
        self.assertAlmostEqual(study.performance.iloc[0, 0], -14.370906709)
        self.assertEqual(worst_drawdown(study.growth["DDPG"]),
                         (pd.Timestamp("2024-12-13"), pd.Timestamp("2026-02-24"), None))

    def test_inconsistent_tables(self):
        for filename, message in [("returns", "Return series"), ("performance", "performance"),
                                  ("allocation", "Action"), ("growth", "Growth")]:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for f in [*RESULTS.glob("*.csv"), RESULTS / "run_config.json"]:
                    shutil.copyfile(f, folder / f.name)
                target = folder / (filename + ".csv")
                frame = pd.read_csv(target, index_col=0)
                frame.iloc[0, 0] += 0.1
                frame.to_csv(target)
                with self.assertRaisesRegex(ValueError, message):
                    read_study(folder)
