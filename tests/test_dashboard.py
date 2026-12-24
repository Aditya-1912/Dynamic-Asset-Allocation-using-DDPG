import unittest

from streamlit.testing.v1 import AppTest

from portfolio.analysis import ROOT, RETURN


class Dashboard(unittest.TestCase):
    def test_views(self):
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.tabs), 4)
        self.assertAlmostEqual(app.dataframe[0].value.loc["PPO", RETURN], 6.92061921)
        app.radio[0].set_value("2025")
        app.radio[1].set_value("Drawdown")
        app.radio[2].set_value("SAC")
        app.selectbox[0].set_value("validation_1").run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.dataframe[0].value.loc["PPO", RETURN], 3.808, delta=.001)
        self.assertIn("SAC", app.subheader[0].value)
        self.assertEqual(len(app.dataframe[2].value), 103)
        self.assertEqual(len(app.dataframe[3].value), 5)
