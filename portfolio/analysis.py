"""Offline portfolio analysis. No training libraries or checkpoint loading required."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ALGOS = ["DDPG", "SAC", "PPO"]
STOCKS = [*ALGOS, "Weekly equal", "Buy and hold"]
INDEX = "NIFTY 50"
WINDOWS = ["validation_1", "validation_2", "historical"]
TICKERS = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "SUNPHARMA.NS", "ITC.NS"]
TARGETS = ["target_" + t for t in TICKERS]
RETURN = "Total return (%)"


def read_curve(folder=RESULTS, window="historical"):
    if window not in WINDOWS:
        raise ValueError("Unknown window")
    prefix = "" if window == "historical" else window + "_"
    data = pd.read_csv(folder / (prefix + "growth.csv"), index_col=0, parse_dates=True)
    expected = STOCKS + ([INDEX] if not prefix else [])
    if data.columns.tolist() != expected or not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("Invalid portfolio columns or dates")
    if not np.allclose(data.iloc[0], 1):
        raise ValueError("Series must begin at 1")
    return data


def drawdowns(levels):
    return levels / levels.cummax() - 1


def metrics(levels):
    """Use 252 sessions per year, sample volatility and zero risk-free rate."""
    if len(levels) < 3 or not np.isfinite(levels.to_numpy()).all() or (levels <= 0).any().any():
        raise ValueError("At least three positive finite closes required")
    r = levels.pct_change(fill_method=None).iloc[1:]
    vol = r.std(ddof=1)
    growth = levels.iloc[-1] / levels.iloc[0]
    return pd.DataFrame({
        RETURN: (growth - 1) * 100,
        "CAGR (%)": (growth ** (252 / len(r)) - 1) * 100,
        "Volatility (%)": vol * np.sqrt(252) * 100,
        "Sharpe": r.mean() / vol.replace(0, np.nan) * np.sqrt(252),
        "Max drawdown (%)": drawdowns(levels).min() * 100,
        "Final value of 100": growth * 100,
    }).rename_axis("strategy")


def period_returns(levels):
    r = levels.pct_change(fill_method=None).iloc[1:]
    return ((1 + r).groupby(r.index.year).prod() - 1) * 100


def slice_year(data, year):
    if year == "Full period":
        return data
    loc = np.flatnonzero(data.index.year == int(year))
    if not len(loc):
        raise ValueError("No closes for this year")
    sub = data.iloc[max(0, loc[0]-1):loc[-1]+1]
    return sub / sub.iloc[0]


def replay(prices, orders, cost, cap=None):
    """Independently mark fractional units to market between logged execution dates."""
    start = prices.index.get_indexer(orders.execution_date)
    stop = prices.index.get_indexer(orders.end_date)
    if ((start < 1).any() or (start >= stop).any() or
            not np.array_equal(start[1:], stop[:-1]) or
            not np.array_equal(prices.index[start-1], orders.signal_date)):
        raise ValueError("Invalid signal, execution or end dates")
    weights = orders[TARGETS].to_numpy()
    if (not np.isfinite(weights).all() or weights.min() < 0 or
            not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-8) or
            (cap is not None and weights.max() > cap + 1e-8)):
        raise ValueError("Invalid target weights or cap violation")
    marks = [1.0]
    units = np.zeros(len(TICKERS))
    traded, paid, before = [], [], []
    price = prices.to_numpy()
    for i, j, target in zip(start, stop, weights):
        value = marks[-1]
        holdings = units * price[i]
        before.append(holdings / value)
        volume = np.abs(value * target - holdings).sum()
        traded.append(volume / value)
        paid.append(volume * cost)
        units = target * (value - paid[-1]) / price[i]
        marks.extend(price[i+1:j+1] @ units)
    series = pd.Series(marks, index=prices.index[start[0]:stop[-1]+1])
    return series, np.array(traded), np.array(paid), np.array(before)
