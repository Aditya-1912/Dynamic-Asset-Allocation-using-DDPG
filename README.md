# Dynamic Asset Allocation with DDPG

**How did a five-stock portfolio end up behaving like a single-stock position?** A Deep Deterministic Policy Gradient (DDPG) agent put **99.84% of starting value in Infosys**. The portfolio led both benchmarks at the end of 2024, then gave up those gains and finished **27.10 percentage points behind the NIFTY 50**.

[Two-page study](reports/DDPG-Study.pdf) · [Technical report](docs/REPORT.md) · [Executed notebook](notebooks/Executed.ipynb) · [Results and charts](results/README.md) · [28 interview questions](docs/INTERVIEW.md) · [Résumé bullets](docs/RESUME.md)

![Growth of 100 and drawdowns for the DDPG portfolio, NIFTY 50 and equal-weight benchmark from March 2024 to February 2026](results/performance.png)

## Results on common trading dates

**12 March 2024 – 27 February 2026** · 487 closing observations · 486 returns · One seed

| Portfolio | Total return | Annual volatility | Sharpe | Max drawdown | Ending value of 100 |
|:---|---:|---:|---:|---:|---:|
| DDPG, fixed action | −14.37% | 24.60% | −0.204 | −34.28% | 85.63 |
| NIFTY 50 | +12.73% | 12.98% | 0.544 | −15.77% | 112.73 |
| Equal-weight buy-and-hold | +0.82% | 12.31% | 0.096 | −16.14% | 100.82 |

The agent changes allocations during training. **The test uses one action** predicted after resetting to the first training observation. The code holds its five coefficients constant and lets prices determine how the value shares evolve. This experiment measures that portfolio over the test window. Daily rebalancing remains an open research question.

The most important training limitation is in the value update. It multiplies wealth by a weighted average of scaled prices between zero and one. Wealth can only stay flat or decline in exact arithmetic. The [technical report](docs/REPORT.md) explains how that affects learning and why the separate test series can still rise.

## Explore the saved run

The [dashboard](assets/dashboard.png), [concentration view](assets/concentration.png) and verifier work offline after installation. They read the archived CSVs without downloading quotes, loading model weights or retraining.

From the project root, using Python 3.12 on Linux or macOS, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m portfolio.verify
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Compare **2024** with **2026** under Performance, switch to Drawdown and open Concentration to see the starting exposure. The dashboard recalculates the comparison for each window.

## Reproduce training

Upload the [clean notebook](notebooks/Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb) to [Google Colab](https://colab.research.google.com/), select a CPU runtime and use **Runtime → Run all**. Cell 52 writes `ddpg_results.zip`. The [reproduction guide](docs/REPRODUCE.md) covers local Jupyter, package versions, checkpoint handling and how to check a fresh export separately.

| Stage | Implementation |
|:---|:---|
| Stocks | Reliance Industries, HDFC Bank, Infosys, Sun Pharma and ITC, in that order |
| Training data | 4,063 shared sessions from 17 September 2007 through 11 March 2024 |
| Observation | Five scaled adjusted closing prices and five current allocations |
| Model | PyTorch and Stable-Baselines3 DDPG, actor 128 → 128, critic 400 → 300 |
| Training | 5,000 steps, seed 42, CPU, learning rate 0.001 |
| Evaluation | Raw action × adjusted closes, matched with the NIFTY 50 and an initially equal-capital portfolio |

## Evidence and project guide

- [Audit](docs/AUDIT.md) and [checksums](SHA256SUMS) connect each result to the uploaded run.
- [Model card](docs/MODEL_CARD.md) describes the exact policy interface, checkpoint and constraints.
- [QuantStats table](results/quantstats/metrics.txt) and [17 charts](results/README.md) cover return distributions, rolling risk and drawdowns.
- [Printable interview guide](reports/Interview-Guide.pdf) and [résumé language](docs/RESUME.md) explain the result and the next experiment.

The sample covers five selected stocks and a single historical split. Trading costs are omitted. The NIFTY 50 price index excludes dividends. This study is for research and education.
