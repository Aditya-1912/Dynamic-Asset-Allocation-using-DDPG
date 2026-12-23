import unittest

from streamlit.testing.v1 import AppTest

from portfolio.analysis import ROOT


class Dashboard(unittest.TestCase):
    def test_window_and_view(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.tabs), 3)
        self.assertAlmostEqual(app.dataframe[0].value.iloc[0, 0], -14.3709067)
        for year, expected in [("2024", 20.181), ("2025", -11.485), ("2026", -19.505)]:
            app.radio[0].set_value(year).run()
            self.assertFalse(app.exception)
            self.assertAlmostEqual(app.dataframe[0].value.iloc[0, 0], expected, delta=0.001)
        app.radio[1].set_value("Drawdown").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio[1].value, "Drawdown")
