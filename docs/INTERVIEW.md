# Interview guide · Dynamic asset allocation

[Project](../README.md) · [Printable guide](../reports/Interview-Guide.pdf) · [Evidence](../results/README.md) · [Technical report](REPORT.md)

## A 20-second explanation

I compared DDPG, SAC and PPO on five Indian stocks. I replaced a single fixed allocation with weekly decisions, added trading costs and tested three seeds. PPO returned 6.92% after fees, ahead of weekly equal weights at 2.17% and behind the NIFTY 50 at 12.73%.

## A 60-second explanation

I started by auditing the simulator. It multiplied wealth by scaled price levels bounded by one, so training wealth could only shrink or stay flat. The old evaluation also used a single decision. I rebuilt it around the returns earned after each weekly trade, with a 30% position cap and fees on both purchases and sales.

I ran three algorithms across three seeds and three chronological windows. On the March 2024 to February 2026 comparison, PPO earned 6.92% and had a 15.27% maximum drawdown. It beat weekly equal weights by 4.75 percentage points but trailed the NIFTY 50 by 5.81 points. Its advantage changed sign across the earlier windows, so I would freeze the protocol and evaluate it on later unseen dates before making a stronger claim.

## 1. Research design

### 01. What question does the project answer?

Can a weekly allocation policy improve net returns or limit losses relative to simple strategies on the same five stocks? I also compare it with the NIFTY 50 to see how the entire stock selection fared against the broader market.

### 02. Why choose continuous actions?

The decision is a percentage of capital for each stock. Five continuous scores let a policy express a wide range of allocations. A deterministic transformation then enforces a fully invested, long-only portfolio and a 30% target cap.

### 03. What changed from the original DDPG project?

The old simulator valued positions using scaled price levels, and the test held one vector fixed. The weekly version learns from subsequent changes in actual adjusted closes. It updates targets repeatedly, accounts for drifting holdings and charges for trading.

### 04. Why was the original reward problematic?

A weighted average of numbers between zero and one cannot exceed one when the weights are nonnegative and sum to one. Multiplying wealth by that number prevents gains. On the archived inputs, even the largest possible multiplier each day would reduce 10,000 to about 0.034 after five steps.

### 05. Why retain the old results?

They show how the project evolved and allow readers to inspect the initial implementation. The new experiment changes several assumptions together. A difference between the two runs cannot establish the causal effect of a single change.

## 2. Market data and timing

### 06. Which stocks did you use?

Reliance Industries, HDFC Bank, Infosys, Sun Pharma and ITC, in that order. The universe covers different businesses, but selecting five known companies retrospectively introduces selection and survivorship risk. The index never enters the policy state.

### 07. What does the policy observe?

Each stock contributes log price changes over 1, 5, 21 and 63 sessions, plus trailing 21-session volatility. These 25 signals combine with five current portfolio weights to form a 30-value observation. The first 63 sessions supply feature history.

### 08. How do you avoid looking ahead?

For an order at the close of session i, the policy sees data only through the previous close. It cannot condition the trade on its execution price. A prefix test verifies that adding the later historical data leaves earlier features unchanged.

### 09. How do you scale the features?

I divide log changes by 0.02 times the square root of their horizon, and volatility by 0.02. A hyperbolic tangent bounds the transformed values. These are fixed scale choices. They do not use future highs, lows or fitted test statistics.

### 10. Can you walk through one actual trade?

The first signal used the 11 March 2024 close. PPO entered on 12 March with 29.47% in HDFC Bank, its largest target. Entry from cash cost 0.10 per 100. By the next execution on 18 March the basket had lost about 0.51% including that fee.

## 3. Learning algorithms

### 11. How does DDPG learn?

Its deterministic actor proposes an action. A critic evaluates the expected discounted reward for state and action pairs. The critic learns from transitions sampled from replay, while the actor adjusts its parameters to increase the critic’s estimate. Gaussian noise supports exploration.

### 12. How is SAC different?

SAC trains a stochastic policy with an entropy term that rewards exploration. It uses two critics and the lower target estimate to reduce overestimation. Entropy tuning is automatic here. Evaluation uses deterministic predictions for a reproducible portfolio.

### 13. How does PPO control its policy updates?

PPO reuses a recent rollout for several optimization passes. Its clipped objective limits the incentive for large changes in the probability ratio of new and previous policies. The clipping parameter is 0.2. A separate divergence threshold can end an update early.

### 14. Is the training comparison fair?

Every fit receives 50,000 environment transitions, two 64-unit hidden layers, the same market information and the same constraints. Optimization work still differs. PPO consumes fresh rollouts, while SAC and DDPG sample from replay. Equal transitions do not imply equal compute.

### 15. Why use ten environments?

They collect interactions from randomly located 104-week segments. PPO collects 100 steps per environment per rollout. DDPG and SAC collect ten transitions per vectorized step. All segments come from the same historical record, so they provide no additional independent market history.

## 4. Portfolio construction

### 16. How do five output scores become portfolio weights?

I clip scores to the range from minus one to one, exponentiate twice each clipped value, and scale those preferences to fill the budget. Any stock that reaches 30% stops receiving capital. The rest share the residual proportionally.

### 17. Can a holding exceed 30%?

Yes, between trades. If a stock rises faster than its peers, its capital share increases. I enforce the cap on the submitted target and let holdings drift until the next execution. The audit checks the targets and reconstructs the drift separately.

### 18. How is the reward calculated?

I compute each stock’s price relative from the execution close to the next execution or the final close. The weighted sum gives gross growth. I multiply it by the fraction of capital left after costs. The reward is 100 times the natural logarithm of that net growth.

### 19. How do you calculate trading costs?

I sum the absolute differences between drifted pre-trade weights and target weights. Each unit traded costs 10 basis points. Moving 10% of wealth from one stock to another involves 10% sold and 10% bought, costing two basis points of the portfolio.

### 20. How do you combine random seeds?

For each algorithm, the three frozen actors see the same combined account. I convert each output to capped weights and average those targets before execution. I also simulate the seeds separately. Their realized returns need not average to the combined portfolio return.

## 5. Evaluation and results

### 21. Why use two validation periods?

The first trains through 2017 and evaluates 2018 to 2020. The second expands training through 2020 and evaluates January 2021 to 11 March 2024. This shows whether the result persists as the market and available training history change.

### 22. Which strategy performed best?

PPO led the learned strategies at 6.92% after fees, followed by SAC at 3.45% and DDPG at −1.42%. Weekly equal weights returned 2.17% and buy and hold returned 0.72%. The NIFTY 50 price index led the entire comparison at 12.73%.

### 23. What does the Sharpe ratio tell you?

It measures average excess return per unit of variability. I use the sample standard deviation of daily returns, a zero risk-free rate and a square-root-of-252 annualization factor. PPO scored 0.339, versus 0.151 for weekly equal weights and 0.544 for the index.

### 24. How do you interpret maximum drawdown?

It is the largest fall from the previous running peak. PPO fell 15.27% from its 27 September 2024 peak to 7 April 2025. The index’s largest loss from a peak was 15.77%. This small observed difference alone is weak evidence of systematic protection.

### 25. How sensitive were results to fees?

DDPG returned 1.41% with no fees and −1.42% at ten basis points. PPO went from 8.42% to 6.92%. The cost study holds target paths fixed. It measures execution sensitivity and does not retrain the policies for each fee assumption.

## 6. Limitations and next steps

### 26. Did PPO consistently beat weekly equal weights?

No. Its gap was −1.06 percentage points in the first validation window, +0.53 in the second and +4.75 in the historical comparison. The result depends on the sample, and the intervals have different lengths.

### 27. Why is the last window described as historical?

The project had already examined those dates before the methodology changed. Each fit respects its chronological boundary, but previous inspection can influence design choices. A later untouched window would provide a stronger confirmation.

### 28. How much did random initialization matter?

DDPG’s individual final returns ranged from −11.70% to +7.42%. PPO’s ranged from +5.07% to +7.26%. Three seeds help reveal variation in optimization, but they all experienced the same market. They cannot provide independent estimates of future market risk.

### 29. How do you know the reported returns are correct?

I rebuilt daily values from units held, execution prices, targets and fees. I matched every seed’s metrics and each combined path, checked that signals preceded orders and verified the archive checksums. These checks establish internal consistency with the supplied prices.

### 30. What would you change before considering live use?

Freeze the protocol, use a point-in-time universe and a total-return index, and evaluate on untouched data. Add realistic execution prices, slippage, liquidity limits and tax assumptions. Monitor turnover and the stability of the advantage over simple allocation rules.
