# Résumé and project summary

[Interview guide](INTERVIEW.md) · [Results](../results/performance.csv) · [Methodology](REPORT.md)

## Two résumé bullets

- Built a weekly portfolio simulator for five NSE equities in Python, Gymnasium and Stable-Baselines3. Trained DDPG, SAC and PPO across three seeds and three expanding windows for 27 fits and 1.35 million environment transitions.
- Reconstructed 5,978 portfolio records to verify holdings, transaction costs and drawdowns. PPO returned 6.92% after fees over 486 historical returns, ahead of weekly equal weights by 4.75 percentage points and behind the NIFTY 50 by 5.81 points.

## Short portfolio description

I investigated how portfolio accounting changes a reinforcement learning experiment. I replaced a reward based on scaled prices with net holding-period returns, separated signal and execution dates, capped target exposures and compared three allocation policies against simple benchmarks. An offline dashboard shows how results changed by seed, period and fee assumption.

## Claims to keep precise

The 1.35 million transitions involve repeated sampling of historical data. The comparison covers one retrospectively selected universe and an already examined final window. The reported returns are cumulative and the NIFTY 50 is a price index. The evidence supports a historical comparison only.
