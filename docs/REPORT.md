# Research report · Weekly portfolio allocation on five NSE stocks

[Study brief (PDF)](../reports/Weekly-Study.pdf) · [Notebook](../notebooks/Executed.ipynb) · [Evidence index](../results/README.md) · [Model card](MODEL_CARD.md)

## Research question

Does adapting the weights of five stocks every week add value after transaction costs? A second question is how much the result depends on the optimizer’s random seed, the period and the assumed fee.

**PPO led the learned strategies in the March 2024 to February 2026 comparison.** It returned 6.92% after costs, versus 2.17% for weekly equal capital, 0.72% for buy and hold and 12.73% for the NIFTY 50 price index. The benefit relative to weekly equal weights was smaller in both earlier validation windows and negative in the first one.

## 1. Why the methodology changed

The [prior experiments](../archive/README.md) exposed two independent problems. First, training multiplied simulated wealth by a long-only weighted average of scaled prices. Each scaled price was bounded by one. Even the most favorable allocation on the first five training rows reduced simulated wealth from 10,000 to approximately 0.034. Reward magnitudes could then vanish. Second, the test built one price basket from one action generated immediately after resetting the environment. That procedure measured a fixed exposure.

The weekly design measures actual adjusted price changes after execution. It updates weights every week and charges for each change from the existing portfolio. It also changes inputs, risk constraints, seeds and training budget. A before-and-after comparison cannot isolate which change caused any observed improvement.

| Model | Fixed-action rerun, gross | Weekly study, net | Difference in points |
|---|---:|---:|---:|
| DDPG | −13.69% | −1.42% | +12.28 |
| SAC | +6.92% | +3.45% | −3.48 |
| PPO | +0.72% | +6.92% | +6.20 |

Differences use unrounded values. The [original three-model rerun](../results/original_performance.csv) supplied the price history. The first DDPG-only run returned −14.37% and remains a separate archived experiment.

## 2. Data and chronology

The frozen snapshot contains 4,550 positive adjusted closes per company, assembled from 4,063 shared training sessions and 487 matched historical closes. Reliance Industries, HDFC Bank, Infosys, Sun Pharma and ITC remain in this order for features, actions and prices. The final period matches the archived NIFTY 50 dates. The market index does not enter the policy.

The first 63 sessions supply feature history. Every order observes log changes over the prior 1, 5, 21 and 63 sessions, a trailing 21-session standard deviation and drifted stock weights. Only prices through the prior available close enter the signal. A fixed transformation bounds the market features. Refitting on a moving historical prefix is unnecessary for this transformation.

| Window | Training data end | Evaluation period | Weekly intervals |
|---|---|---|---:|
| First validation | 29 Dec 2017 | 1 Jan 2018 – 31 Dec 2020 | 157 |
| Second validation | 31 Dec 2020 | 1 Jan 2021 – 11 Mar 2024 | 167 |
| Historical comparison | 11 Mar 2024 | 12 Mar 2024 – 27 Feb 2026 | 103 |

Each evaluation starts in cash. Each model is trained from scratch and frozen before its window. Earlier evaluation history enters later training sets, so these are expanding chronological splits with overlapping training samples. The final period was inspected during development of the prior experiment. It remains useful for comparing protocols but cannot provide an untouched confirmation.

## 3. Accounting for risk and execution

Each actor maps the same 30-value observation to five scores. Exponentiated preferences are allocated proportionally until a stock reaches 30% of the target. Any remaining budget is assigned among the uncapped names. Each algorithm trades the mean of three capped targets. Each seed also trades separately in an independent account.

At an execution close, the simulator calculates the amount required to move from the drifted weights to the next target. The proportional fee is 10 basis points times the sum of absolute weight changes. Both legs of a switch count. A complete initial investment from cash costs 0.10 per 100. There is no final liquidation.

A stock basket holds constant fractional shares until its next decision. Over a holding interval the reward is 100 times the natural logarithm of net ending wealth divided by pre-trade wealth. The simulator updates the next observation using prices through the last session before the next execution. The previous holdings still earn their return through execution itself.

The notebook separately reports the growth of one unit at each daily close. Volatility and zero-rate Sharpe use 252 trading days. Drawdown uses each portfolio’s own high-water mark. The first daily return includes the entry charge.

## 4. Main results

| Portfolio | Cumulative | CAGR | Annual volatility | Sharpe | Worst drawdown |
|---|---:|---:|---:|---:|---:|
| DDPG | −1.42% | −0.74% | 13.04% | 0.008 | −17.85% |
| SAC | +3.45% | +1.77% | 12.78% | 0.201 | −16.34% |
| PPO | +6.92% | +3.53% | 12.54% | 0.339 | −15.27% |
| Weekly equal | +2.17% | +1.12% | 12.45% | 0.151 | −16.10% |
| Buy and hold | +0.72% | +0.37% | 12.31% | 0.092 | −16.14% |
| NIFTY 50 | +12.73% | +6.41% | 12.98% | 0.544 | −15.77% |

![Growth of 100 and drawdown paths](../results/growth_drawdown.png)

PPO’s largest drawdown ran from the 27 September 2024 high to the 7 April 2025 low. Its maximum decline was approximately half a percentage point shallower than the index’s. This small difference does not establish reliable downside protection.

PPO gained 16.96% during the 2024 portion, above the index’s 5.86%. In 2025 the corresponding returns were 3.81% and 10.51%. During January and February 2026 PPO declined 11.94% while the index declined 3.64%. A strategy can lead for part of a period and still trail by its end.

## 5. Robustness

### Which decisions mattered across dates?

![Net cumulative gaps compared with a weekly equal-weight basket](../results/benchmark_gaps.png)

PPO’s gap to weekly equal weights was −1.06 points in the first validation period, +0.53 in the second and +4.75 in the historical comparison. SAC led the first period at 70.60%. Buy and hold led the second at 80.15%. The index is available only for the historical period. The differing window lengths make direct comparisons of cumulative magnitudes across windows less useful than within-window comparisons.

### How much did training vary?

The [individual runs](../results/individual_seeds.csv) show final returns of −11.70%, −2.59% and +7.42% for DDPG. PPO’s individual outcomes were +6.84%, +7.26% and +5.07%. Those models experienced the same underlying stock returns. These spreads describe random initialization and training, with no claim of statistical significance.

### Did costs change the sign?

| Strategy | Average traded after entry | Fees per 100 initially invested | Return at 0 bps | Return at 25 bps |
|---|---:|---:|---:|---:|
| DDPG | 26.73% | 3.02 | +1.41% | −5.51% |
| SAC | 22.84% | 2.68 | +5.99% | −0.26% |
| PPO | 12.66% | 1.55 | +8.42% | +4.71% |

Fees in the middle column use 10 basis points. They sum cash charges on a changing capital base. The difference between gross and net compounded returns also includes the subsequent gains or losses on those amounts. DDPG was positive before costs and negative at the central fee assumption. The [sensitivity table](../results/cost_sensitivity.csv) revalues the recorded targets without retraining.

![Three weekly allocation histories](../results/weekly_weights.png)

## 6. External validity and future tests

- **Selection.** Five surviving firms chosen retrospectively cover a narrow universe. A point-in-time investable list would better account for delistings and changing eligibility.
- **Index treatment.** A total-return index would better match adjusted stock prices that can reflect distributions. The current NIFTY 50 figure is a gross price-index result.
- **Execution.** Close-price fractional allocation assumes exact execution of percentages decided earlier. Real orders introduce slippage, taxes, lot sizes and varying liquidity.
- **Evidence.** Historical splits share training observations. Three seeds cannot measure future market uncertainty. A later period kept untouched until the protocol is fixed is the next confirmatory test.
- **Attribution.** Compare the fixed and weekly rules under the same features and transaction assumptions. Then vary only the fee, cap or rebalancing frequency, one at a time. Predefine the primary comparator before inspecting the new data.

[Verification record](AUDIT.md) · [Reproduction steps](REPRODUCE.md) · [Research references](../README.md#references)
