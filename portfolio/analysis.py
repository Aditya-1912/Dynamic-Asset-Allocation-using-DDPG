"""Compute every headline metric directly from aligned portfolio levels."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SERIES = ["DDPG", "NIFTY 50", "Equal weight"]
TICKERS = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "SUNPHARMA.NS", "ITC.NS"]
SESSIONS = 252


def drawdowns(levels):
    """Drawdown in decimal units, including the starting balance in the peaks."""
    return levels.div(levels.cummax()) - 1


def metrics(levels):
    """Use sample standard deviations and zero risk-free rate, as in Cell 48."""
    if len(levels) < 3:
        raise ValueError("At least three closes are required for sample volatility")
    if not np.isfinite(levels.to_numpy()).all() or (levels <= 0).any().any():
        raise ValueError("All levels must be positive and finite")
    returns = levels.pct_change(fill_method=None).iloc[1:]
    std = returns.std(ddof=1)
    return pd.DataFrame({
        "Total return (%)": (levels.iloc[-1] / levels.iloc[0] - 1) * 100,
        "Annual volatility (%)": std * np.sqrt(SESSIONS) * 100,
        "Sharpe": returns.mean() / std.replace(0, np.nan) * np.sqrt(SESSIONS),
        "Max drawdown (%)": drawdowns(levels).min() * 100,
    }).rename_axis("Series")


def period_returns(levels):
    """Compound by calendar year, including the move from the previous year-end."""
    r = levels.pct_change(fill_method=None).iloc[1:]
    return ((1 + r).groupby(r.index.year).prod() - 1).mul(100).rename_axis("Year")


def worst_drawdown(levels):
    """Return the last prior peak, valley and first recovery date for one series."""
    drops = drawdowns(levels)
    valley = drops.idxmin()
    before = levels.loc[:valley]
    peak = before[before == before.max()].index[-1]
    after = levels.loc[valley:]
    recovered = after[after >= levels.loc[peak]]
    return peak, valley, recovered.index[0] if len(recovered) else None


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Study:
    growth: pd.DataFrame
    returns: pd.DataFrame
    performance: pd.DataFrame
    allocation: pd.DataFrame
    training: pd.DataFrame
    config: dict


def read_study(folder=RESULTS):
    """Check the numeric export without loading the serialized policy."""
    folder = Path(folder)
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    expected = {
        "tickers": TICKERS, "model": "DDPG", "benchmark": "^NSEI", "seed": 42,
        "train_start": "2007-09-17", "test_start": "2024-03-12",
        "test_end_exclusive": "2026-02-28", "timesteps": 5000, "initial_balance": 10000,
    }
    for key, value in expected.items():
        _require(config.get(key) == value, f"Unexpected configuration for {key}")

    def table(name, index_name):
        frame = pd.read_csv(folder / f"{name}.csv", index_col=0)
        _require(frame.index.name == index_name, f"Wrong {name} index")
        if index_name == "Date":
            frame.index = pd.to_datetime(frame.index, format="%Y-%m-%d", errors="raise")
            _require(frame.index.is_monotonic_increasing, f"Out-of-order dates in {name}")
            _require(list(frame) == SERIES, f"Wrong series in {name}")
        _require(frame.index.is_unique and not frame.index.hasnans, f"Invalid {name} index")
        frame = frame.astype(float)
        _require(np.isfinite(frame.to_numpy()).all(), f"Non-finite value in {name}")
        return frame

    growth = table("growth", "Date")
    returns = table("returns", "Date")
    summary = table("performance", "Series")
    allocation = table("allocation", "Ticker")
    training = table("training_statistics", "Ticker")
    _require(len(growth) >= 3 and np.allclose(growth.iloc[0], 1, rtol=0, atol=1e-10),
             "Growth must start at one")
    _require(pd.Timestamp(config["test_start"]) <= growth.index[0] < growth.index[-1]
             < pd.Timestamp(config["test_end_exclusive"]), "Dates outside the test period")
    _require(returns.index.equals(growth.index[1:]), "Return dates do not match growth")
    _require(np.allclose(returns, growth.pct_change(fill_method=None).iloc[1:],
                         rtol=0, atol=1e-10), "Return series disagrees with growth")
    recomputed = metrics(growth)
    _require(list(summary.index) == SERIES and summary.columns.equals(recomputed.columns),
             "Unexpected performance table")
    _require(np.allclose(summary, recomputed, rtol=0, atol=1e-8),
             "Reported performance disagrees with growth")
    _require(list(allocation.index) == list(training.index) == TICKERS, "Wrong ticker order")
    _require(list(training) == ["Annualized mean (%)", "Annualized volatility (%)"]
             and (training.iloc[:, 1] >= 0).all(), "Invalid training summary")
    _require(list(allocation) == ["Raw action", "Action share (%)", "Starting value share (%)"],
             "Invalid allocation columns")
    raw, shares, capital = (allocation[key] for key in allocation)
    _require(raw.between(0, 1).all() and raw.sum() > 0, "Action outside the model domain")
    _require(np.allclose(100 * raw / raw.sum(), shares, rtol=0, atol=1e-5),
             "Action shares disagree with raw action")
    _require(capital.between(0, 100).all() and abs(capital.sum() - 100) < 1e-6
             and (capital.eq(0) == raw.eq(0)).all(), "Invalid starting value shares")
    return Study(growth, returns, summary, allocation, training, config)
