"""Verify a saved weekly study without deserializing Python models."""

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .analysis import (ALGOS, INDEX, RESULTS, ROOT, STOCKS, TARGETS, TICKERS, WINDOWS,
                       drawdowns, metrics, read_curve, replay)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, name):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8, err_msg=name)


def verify_manifest():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name)
    clean = json.loads(next((ROOT/"notebooks").glob("Dynamic*.ipynb")).read_bytes())
    run = json.loads((ROOT/"notebooks/Executed.ipynb").read_bytes())
    for a, b in zip(clean["cells"], run["cells"], strict=True):
        require(a["cell_type"] == b["cell_type"] and
                "".join(a["source"]) == "".join(b["source"]), "Notebook sources disagree")
        if a["cell_type"] == "code":
            require(not a["outputs"] and a["execution_count"] is None, "Expected clean inputs")
            require(all(o["output_type"] != "error" for o in b["outputs"]), "Notebook error")
    code = [c for c in run["cells"] if c["cell_type"] == "code"]
    require([c["execution_count"] for c in code] == list(range(1, 20)), "Cell sequence")
    print(f"{len(lines)} checksums and 19 executed cells verified.")


def verify_tables(folder, config):
    prices = pd.read_csv(folder/"adjusted_prices.csv", index_col=0, parse_dates=True)
    require(prices.columns.tolist() == TICKERS and prices.index.is_unique and
            prices.index.is_monotonic_increasing and (prices > 0).all().all(), "Price inputs")
    log = pd.read_csv(folder/"execution_log.csv", parse_dates=["signal_date", "execution_date", "end_date"])
    summary = pd.read_csv(folder/"all_windows.csv", index_col=[0, 1])
    seeds = pd.read_csv(folder/"individual_seeds.csv", index_col=[0, 1, 2])
    cost = config["fee_bps_per_traded_unit"] / 10000
    scenarios = pd.read_csv(folder/"cost_sensitivity.csv", index_col=0)
    expected_groups = set()
    for window in WINDOWS:
        curve = read_curve(folder, window)
        spec = config["windows"][window]
        dates = prices.loc[spec["start"]:spec["end"]].index
        require(curve.index.equals(dates) and spec["fit_end"] < spec["start"], "Window boundary")
        weeks = dates.to_period("W-FRI")
        starts = dates[np.r_[0, np.flatnonzero(weeks[1:] != weeks[:-1]) + 1]]
        starts = starts[starts < dates[-1]]
        require(len(starts) == spec["decisions"], "Week count")
        table = metrics(curve)
        same(table, summary.loc[window].loc[table.index, table.columns], window)
        for strategy in STOCKS:
            for seed in ["combined"] + ([str(n) for n in config["seeds"]] if strategy in ALGOS else []):
                expected_groups.add((window, strategy, seed))
                orders = log[(log.window == window) & (log.strategy == strategy) & (log.seed == seed)]
                require(np.array_equal(orders.execution_date, starts) and orders.end_date.iloc[-1] == dates[-1],
                        "Missing or extra trade date")
                cap = config["target_cap"] if strategy in ALGOS else None
                path, traded, paid, before = replay(prices, orders, cost, cap)
                same(before, orders[["before_" + t for t in TICKERS]], "Drifted weights")
                same(traded, orders.traded_fraction, "Traded volume")
                same(100*paid, orders.cost_per_100_initial, "Fees")
                same(traded*cost, orders.fee_fraction, "Fee fractions")
                same(path.loc[starts], orders.nav_before, "Pre-trade equity")
                same(path.loc[orders.end_date].to_numpy()/orders.nav_before-1, orders.net_return, "Net return")
                if strategy == "Weekly equal":
                    same(orders[TARGETS], 0.2, "Weekly equal weights")
                if strategy == "Buy and hold":
                    same(traded.sum(), 1, "Buy and hold turnover")
                if seed == "combined":
                    same(path, curve[strategy], strategy)
                    row = summary.loc[(window, strategy)]
                    if window == "historical":
                        for col in scenarios:
                            value = replay(prices, orders, float(col)/10000, cap)[0].iloc[-1]
                            same(100*(value-1), scenarios.loc[strategy, col], "Fee sensitivity")
                else:
                    row = seeds.loc[(window, strategy, int(seed))]
                    same(metrics(path.to_frame()).iloc[0], row[table.columns], "Seed results")
                same([traded.sum(), 100*paid.sum()], row.iloc[-2:], "Total turnover and fees")
    require(set(log.groupby(["window", "strategy", "seed"]).groups) == expected_groups, "Extra groups")
    same(pd.read_csv(folder/"performance.csv", index_col=0), summary.loc["historical"], "Final summary")
    for name, expected in [("daily_returns", curve.pct_change(fill_method=None).iloc[1:]),
                           ("drawdowns", drawdowns(curve))]:
        saved = pd.read_csv(folder/f"{name}.csv", index_col=0, parse_dates=True)
        require(saved.index.equals(expected.index) and saved.columns.equals(expected.columns), name)
        same(saved, expected, name)
    original = pd.read_csv(folder/"original_growth.csv", index_col=0, parse_dates=True)
    require(original.index.equals(curve.index), "Original dates")
    same(original[INDEX], curve[INDEX], "Index baseline")
    print(f"{len(log):,} trade records, {len(expected_groups)} paths and {len(curve)-1} historical returns verified.")


def verify_zip(path, archived=False):
    with tempfile.TemporaryDirectory() as tmp, ZipFile(path) as z:
        manifest = dict(line.split("  ", 1)[::-1] for line in z.read("SHA256SUMS").decode().splitlines())
        require(sorted(z.namelist()) == sorted([*manifest, "SHA256SUMS"]), "Unexpected archive members")
        config = json.loads(z.read("settings.json"))
        if archived:
            require(config["seeds"] == [42, 73, 101] and config["steps_per_fit"] == 50000 and
                    config["target_cap"] == 0.30 and config["fee_bps_per_traded_unit"] == 10, "Run design")
        models = {f"{w}_{a}_seed{s}.zip": s for w in WINDOWS for a in ALGOS for s in config["seeds"]}
        require(set(models) == {n for n in manifest if n.endswith(".zip")}, "Unexpected model set")
        for name, digest in manifest.items():
            require(Path(name).name == name and "\\" not in name, "Archive paths must be flat")
            data = z.read(name)
            require(hashlib.sha256(data).hexdigest() == digest, name)
            if name in models:
                with ZipFile(io.BytesIO(data)) as model:
                    meta = json.loads(model.read("data"))
                    require(model.testzip() is None and "policy.pth" in model.namelist() and
                            meta["num_timesteps"] == config["steps_per_fit"] and
                            meta["seed"] == models[name], f"Checkpoint mismatch {name}")
            else:
                if archived:
                    require((RESULTS/name).read_bytes() == data, f"File differs from export {name}")
                (Path(tmp)/name).write_bytes(data)
        verify_tables(Path(tmp), config)
        print(f"{len(models)} checkpoints verified without loading weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Check another weekly ZIP, including quick runs")
    args = parser.parse_args()
    if args.export:
        verify_zip(args.export)
    else:
        verify_manifest()
        verify_zip(RESULTS/"weekly_allocation_results.zip", archived=True)


if __name__ == "__main__":
    main()
