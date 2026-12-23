# A five-stock DDPG portfolio concentrated in Infosys

[Study brief](../reports/DDPG-Study.pdf) · [Notebook](../notebooks/Executed.ipynb) · [Data](../results/README.md) · [Audit](AUDIT.md)

## Research question

How did a portfolio constructed from one learned action compare with an Indian market index and a passive portfolio of the same five stocks? The second reference holds the stock selection constant. It asks whether the learned coefficients improved on a simple allocation of equal initial capital.

**The portfolio lagged both references.** It lost 14.37%, trailing the NIFTY 50 by 27.10 percentage points and equal weight by 15.19 points. Annual volatility was 24.60%, almost twice the equal-weight portfolio's 12.31%. The DDPG portfolio's effective number of initial holdings was 1.003 out of five.

## 1. Study design

| Phase | Dates | Observations | Role |
|:---|:---|---:|:---|
| Training | 17 Sep 2007 – 11 Mar 2024 | 4,063 common closes | Fit the scaler and train the agent |
| Test, stock histories | 12 Mar 2024 – 27 Feb 2026 | 488 closes per stock | Form the fixed-action and equal-capital portfolios |
| Matched test | 12 Mar 2024 – 27 Feb 2026 | 487 common closes | Compare all three series on identical dates |
| Daily return sample | 13 Mar 2024 – 27 Feb 2026 | 486 intervals | Estimate volatility, Sharpe and total growth |

Yahoo Finance supplied daily data through `yfinance` with `auto_adjust=True`. The 28 February 2026 download cutoff is exclusive. The universe spans five NSE listings and excludes the index used as the market benchmark.

**Three quantities serve distinct purposes.** Cells 05–17 summarize open-to-close percentage changes, excluding overnight moves. Cells 23–25 scale the adjusted closing price of each stock using the training minimum and maximum. Cells 46–50 use close-to-close growth on matched dates for portfolio comparisons. An annualized mean from the first calculation cannot substitute for a realized test return.

[Training summary](../results/training_statistics.csv) · [Training scatter plot](../results/training_risk_return.png)

## 2. Policy and simulator

Let $x_t$ be five min–max scaled prices and $w_{t-1}$ the current allocation. The observation is their concatenation, $s_t=[x_t,w_{t-1}]$. The environment starts from equal weights and a balance of 10,000. The DDPG actor proposes five continuous action components. During training, the environment clips them to $[0,1]$ and divides by their sum. An all-zero vector raises an error.

The actor has two hidden layers with 128 units each. The critic takes state and action and has hidden widths 400 and 300. Experience replay supplies batches of 256 transitions. Gaussian noise supports exploration. Slowly updated target networks stabilize the learning target. In standard DDPG notation, the critic target for a transition with terminal flag $d_t$ is

```math
y_t = r_t + 0.99(1-d_t)Q_{\mathrm{target}}\left(s_{t+1},\mu_{\mathrm{target}}(s_{t+1})\right).
```

The critic minimizes squared prediction error. The actor maximizes the critic's estimated value of its proposed action. The run used a learning rate of 0.001 and a target update coefficient of 0.005. The [model card](MODEL_CARD.md) lists the saved settings. No Sharpe penalty or covariance constraint enters the reward.

### A diagnostic that changes the interpretation

Cell 18 implements the following update using **the current scaled price row**.

```math
V_{t+1}=V_t\,w_t^\top x_t,\qquad r_t=V_{t+1}-V_t.
```

Because the weights are nonnegative and sum to one, the multiplier is a convex combination of numbers in $[0,1]$. With positive initial wealth, $0\le V_{t+1}\le V_t$ up to rounding. At a constant illustrative multiplier of 0.5, the simulated balance falls from 10,000 to about 9.77 in ten steps. Rewards can become very small even when quoted prices rise.

This identifies a weakness in the learning signal. It does not establish the cause of the Infosys concentration. That requires a controlled run changing only the reward. The test series can rise because it uses a separate price calculation.

## 3. From one action to a portfolio

Cell 32 resets the environment to the **first training row** and requests one deterministic prediction. The model therefore never observes a test-period state. Cell 46 uses the raw action $a$ as coefficients on adjusted closes $P_t$. The growth factor at date $t$ and the starting share of stock $i$ are

```math
G_t=\frac{a^\top P_t}{a^\top P_0},\qquad b_{i,0}=\frac{a_iP_{i,0}}{a^\top P_0}.
```

Multiplying every coefficient by a common positive constant cancels in this ratio. A large nominal stock price can still create a large value contribution. Dividing the action by its sum for display does not remove that effect.

| Ticker | Raw action | Share of action | Starting value |
|:---|---:|---:|---:|
| RELIANCE.NS | 0.0016232431 | 0.162061% | 0.162588% |
| HDFCBANK.NS | 0 | 0% | 0% |
| INFY.NS | 1.0000000000 | 99.837921% | 99.837393% |
| SUNPHARMA.NS | 0.0000001788 | 0.000018% | 0.000019% |
| ITC.NS | 0 | 0% | 0% |

![Normalized action and first-day value shares](../results/allocation.png)

The squared starting capital fractions sum to 0.996753. Their reciprocal, $1/\sum_i b_{i,0}^2$, gives 1.003 effective holdings. At equal starting capital the same measure is five. A five-stock opportunity set provided almost no diversification in the learned portfolio.

## 4. Benchmark construction and outcomes

The NIFTY 50 reference divides each index close by its first matched close. The equal-weight reference rebases each stock to one on that date and averages the five growth factors. This gives every stock a 20% starting share and allows the weights to drift. Both references use the same matched dates as the learned portfolio.

| Series | Total return | Annual volatility | Sharpe | Max drawdown |
|:---|---:|---:|---:|---:|
| Fixed-action DDPG | −14.37% | 24.60% | −0.204 | −34.28% |
| NIFTY 50 | +12.73% | 12.98% | 0.544 | −15.77% |
| Equal weight | +0.82% | 12.31% | 0.096 | −16.14% |

For daily simple returns, volatility is the sample standard deviation times $\sqrt{252}$. Sharpe uses the arithmetic mean divided by that standard deviation, multiplied by $\sqrt{252}$, with a zero risk-free rate. Drawdown divides the current level by the running peak and subtracts one. The minimum of that series is the maximum drawdown, reported with its negative sign.

![Portfolio levels from a common base and drawdowns](../results/performance.png)

### The reversal

| Return window | DDPG | NIFTY 50 | Equal weight |
|:---|---:|---:|---:|
| First matched close to end of 2024 | +20.18% | +5.86% | +13.45% |
| Calendar 2025 | −11.49% | +10.51% | +0.85% |
| End of 2025 to 27 Feb 2026 | −19.50% | −3.64% | −11.88% |

The portfolio reached **127.83 per 100** on 13 December 2024. It sank to **84.02** on 24 February 2026 and closed the test at **85.63**. That explains how a 14.37% end-to-end loss can coexist with a 34.28% peak-to-trough fall. QuantStats dates the first underwater session to 16 December 2024. The earlier date marks the peak itself.

The first and last year are partial. The annual segments compound. Adding them would overstate the final value. The portfolio had a daily-return correlation of 0.479 with the index. A low correlation alone did not protect against the drawdown.

## 5. Boundaries of the evidence

- **Design.** Only the training loop changes allocations repeatedly. A comparison with scheduled rebalancing requires another test.
- **Selection.** The five companies were chosen with knowledge of which names survived. One seed and one split provide no estimate of variation across seeds or market regimes.
- **Timing.** The scaler excludes the test period, but its extrema use the full training window. This gives early training observations information about later training prices. A live simulation would fit preprocessing on past observations at each decision date.
- **Comparability.** Adjusted stock prices can reflect distributions. The NIFTY 50 price index excludes dividends. A total-return index would improve comparability.
- **Execution.** The study omits trading costs, slippage, taxes and liquidity limits. The action represents a mathematical price basket without lot sizing or execution simulation.

## 6. Follow-up experiments

| Question | Controlled comparison | Measurements |
|:---|:---|:---|
| Does the reward drive concentration? | Change only the simulator to use next-period wealth changes computed from tradable returns. Keep the single-action test. | Reward magnitude by step, effective holdings, return and drawdown |
| Does rebalancing add value? | Freeze a policy. Compare one initial action with scheduled predictions using only data available before each trade. | Excess return, turnover and net performance after costs |
| Does limiting exposure improve the trade-off? | Compare unconstrained weights with a prespecified position cap and an equal-capital reference. | Largest exposure, volatility and downside risk |
| Does the result persist? | Lock settings on validation data and run paired seeds across rolling windows and historical universes. | Distribution of paired benchmark differences and uncertainty intervals |

The existing test has already been inspected. Reserve a later untouched window for confirmatory comparisons. Keep this run as a baseline even if a subsequent model improves.

## References

- Lillicrap et al., [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971).
- [Stable-Baselines3 DDPG implementation](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ddpg.html) and [QuantStats](https://github.com/ranaroussi/quantstats).
- [Yahoo Finance downloader](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) and [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html).
- Related project context from [Abhijit Solanki’s asset allocation repository](https://github.com/abhijitsolanki/Dynamic_Asset_Allocation_using_Deep_Reinforcement_Learning). Its reported figures refer to a different study. The results above use the five-stock notebook archived here.
