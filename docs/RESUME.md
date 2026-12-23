# Portfolio and résumé language

## Project title

**Dynamic Asset Allocation with Deep Reinforcement Learning**

Python, PyTorch, Stable-Baselines3, Gym, pandas, QuantStats, Streamlit

## Two résumé bullets

- Trained a DDPG actor–critic on 4,063 shared trading sessions across five NSE stocks and compared a fixed-action portfolio with the NIFTY 50 and an equal-weight benchmark over 486 return intervals.
- Built an offline dashboard and verification suite that reproduced 12 performance metrics, identified 99.84% starting exposure to Infosys and traced a 34.28% maximum drawdown to its peak and trough.

## Short alternative

Evaluated a five-stock DDPG portfolio against two benchmarks, diagnosed extreme concentration and documented a reward-design limitation that can suppress the training signal.

## Portfolio description

A five-stock strategy can behave like a single position. In this experiment, Infosys accounted for 99.84% of initial value. The portfolio gained 20.18% in the 2024 portion of the test and finished the full period down 14.37%, versus a 12.73% gain for the NIFTY 50. The project includes the trained checkpoint, both notebooks, an interactive comparison and a reproducible analysis of why the training and testing calculations differ.

## Evidence for each claim

| Claim | Where to verify it |
|---|---|
| Training size and policy | [Executed notebook](../notebooks/Executed.ipynb), Cells 22, 29–32 |
| Concentration | [Allocation CSV](../results/allocation.csv), starting value column |
| Comparison and risk | [Summary CSV](../results/performance.csv) and [return history](../results/returns.csv) |
| Audit and drawdown | [Verification](AUDIT.md) and [metric code](../portfolio/analysis.py) |

Keep the scope explicit. The test held one action fixed. The evidence does not support claims of daily test-time rebalancing, index outperformance, live trading or risk-adjusted reward optimization.
