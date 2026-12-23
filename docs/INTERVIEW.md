# Interview preparation

[Printable guide](../reports/Interview-Guide.pdf) · [Results](../results/README.md) · [Technical report](REPORT.md) · [Résumé bullets](RESUME.md)

## A 20-second explanation

I used DDPG to study portfolio allocation across five Indian stocks. The agent could change positions during training. I evaluated one fixed action against the NIFTY 50 and equal weight. Infosys made up 99.84% of starting value, and the portfolio lost 14.37%. I traced the gap between the learning objective and the way the test portfolio was constructed.

## A 60-second explanation

I wanted to see whether a continuous-action agent could improve on simple allocation rules. I trained DDPG on 4,063 shared trading sessions. The state combined five scaled prices and five current allocations. I froze the model and used its prediction after reset to build one portfolio. I compared it with the NIFTY 50 and an equal-capital investment in the same stocks over 486 matched returns.

The portfolio initially led the benchmarks but finished 27.10 percentage points behind the index. It was essentially an Infosys position. The most useful finding came from inspecting the simulator. Multiplying wealth by a weighted average of scaled prices bounds the multiplier at one. That weakens the learning signal. I would first isolate the effect of switching to next-period returns, then compare fixed and scheduled decisions with costs on untouched data.

## Questions about the experiment

### 1. Why use DDPG for asset allocation?

Each of the five outputs is continuous. DDPG learns a deterministic policy and a critic that scores state–action pairs. Discretizing every possible allocation would create a large action space. A natural follow-up is to test whether the additional complexity improves on equal weight.

### 2. What went into the observation?

Five adjusted closes scaled separately using the training period, followed by the current five allocations. The simulator begins with 20% in each stock. The descriptive intraday return table is separate from these ten inputs.

### 3. What did the action mean?

It was a five-component vector bounded by zero and one. During training the simulator divided clipped components by their sum. At evaluation, the code used the raw components as coefficients on prices. The normalization shown in the allocation exhibit is for interpretation.

### 4. Was the evaluation dynamic?

The simulator asked the agent for actions repeatedly during training. Cell 32 made one deterministic prediction after reset, and Cell 46 kept the same coefficients throughout the test. Prices changed the value shares. No new policy decisions took place during testing.

### 5. Where did the first test decision come from?

Reset returned the first **training** row and equal allocations. It did not provide the latest available pre-test state. A realistic walk-forward experiment would construct the observation from information known immediately before each trade.

### 6. How did the experiment use dates?

Training ran from 17 September 2007 through 11 March 2024. Stock test histories began on 12 March 2024 and ended on 27 February 2026. The five stock tables each contained 488 sessions. Intersecting with the benchmark produced 487 closes, hence 486 return intervals.

### 7. Did fitting the scaler on training data prevent leakage?

It kept test extrema out of training. There is a subtler timing issue. A price in 2007 was transformed using extrema from as late as 2024. A causal replay should use a trailing or expanding window fit before each decision.

### 8. Why include two benchmarks?

The NIFTY 50 measures broad market performance. Equal weight holds the same five names as the agent. That helps separate the choice of stocks from the decision about how much exposure to take in each.

## Questions about reinforcement learning

### 9. How do the actor and critic learn?

The actor maps the state to an action. The critic predicts discounted future reward for the pair. The critic fits a bootstrapped target with squared error. The actor changes its parameters in the direction that increases the critic's estimate. The [model card](MODEL_CARD.md) lists the layer widths and optimization settings.

### 10. What would you write on a whiteboard for the Bellman target?

For reward $r$, next state $s'$, terminal flag $d$, target actor $\mu'$ and target critic $Q'$, the target is $y=r+\gamma(1-d)Q'(s',\mu'(s'))$. A terminal transition has zero continuation value. The saved discount is 0.99.

### 11. Why use a replay buffer?

Nearby market observations are highly dependent. Sampling past transitions mixes observations and lets the agent reuse experience. It cannot turn one historical price path into many independent market regimes. The configured capacity is one million, but the run took only 5,000 steps.

### 12. How did the agent explore?

The wrapper supplied Gaussian action noise with standard deviation 0.1. Its noise-setting change occurs after the learning call. It would be inaccurate to describe the recorded run as using a continuous noise-decay schedule. Prediction used deterministic inference.

### 13. Why do target networks matter?

An immediately changing training target can amplify critic errors. Soft updates blend the learned and target parameters with a coefficient of 0.005. This slows the movement of the target while the online networks update.

### 14. How was the reward calculated?

The simulator multiplied current wealth by a weighted sum of the current scaled closing prices. Reward equaled the change in simulated wealth. The experiment did not optimize Sharpe or penalize volatility explicitly.

### 15. What is the strongest criticism of the reward?

The multiplier is a convex combination of numbers between zero and one. Wealth cannot increase in exact arithmetic. A balance of 10,000 multiplied by 0.5 ten times falls to 9.77. Reward magnitude can vanish for numerical reasons unrelated to trading skill.

### 16. If training wealth cannot increase, how did the portfolio gain in 2024?

The evaluation used a different equation. It tracked the weighted sum of actual adjusted closes, divided by its starting value. Prices can rise, so that series can rise. The gap between the two equations is precisely what the next experiment should address.

### 17. Why might this problem be only partially observable?

The same scaled price and allocation vector can occur in different market regimes. History, volatility and liquidity are absent. Also, the simulator uses wealth in the reward calculation without including it in the observation. Treating the ten inputs as a sufficient Markov state would require justification.

## Questions about the results

### 18. What were the headline figures?

| Series | Total return | Volatility | Sharpe | Drawdown |
|---|---:|---:|---:|---:|
| DDPG | −14.37% | 24.60% | −0.204 | −34.28% |
| NIFTY 50 | +12.73% | 12.98% | 0.544 | −15.77% |
| Equal weight | +0.82% | 12.31% | 0.096 | −16.14% |

Subtract the benchmark from the portfolio to get a gap of −27.10 **percentage points** versus NIFTY 50. A percentage-point gap is an arithmetic difference in returns.

### 19. How diversified was it?

Infosys accounted for 99.8374% of starting value. Reliance contributed about 0.1626%, Sun Pharma a trace and the other two zero. The reciprocal of the sum of squared capital fractions was 1.003 effective holdings. The same calculation gives five for a 20% allocation to every name.

### 20. Are normalized actions the same as value weights?

Imagine two stocks priced at ₹100 and ₹400 with equal coefficients. The normalized action is 50% for each. Their initial value contributions are 20% and 80%. The dashboard displays both definitions to prevent confusion.

### 21. Can you explain the −34.28% drawdown?

A base of 100 reached 127.83 on 13 December 2024, then fell to 84.02 on 24 February 2026. Dividing the trough by the peak and subtracting one gives about −34.28%. The portfolio finished at 85.63. The total loss is smaller because it starts at 100.

### 22. What changed after 2024?

DDPG gained 20.18% in the first partial year. It lost 11.49% in 2025 and 19.50% through 27 February 2026. These returns compound. The data show a reversal, but the export alone cannot identify a particular news event or establish a causal explanation.

### 23. How would you explain the negative Sharpe ratio?

With a zero risk-free rate, the mean daily return was negative. I divide that mean by the sample standard deviation and scale by the square root of 252. This measures historical average excess return per unit of volatility. It cannot diagnose why the policy selected Infosys.

### 24. Is the index comparison fair?

Both series use common dates, but the NIFTY 50 price index excludes dividends while adjusted prices may include them. I would add a total-return index. Equal weight already uses the same stock series as DDPG.

### 25. How did you verify the results?

I compared the clean and executed notebook sources, checked the exported action and the first close, recomputed day-to-day changes from the growth series, and reconstructed all 12 headline metrics. Checksums identify the exact archived files. Raw prices and a fitted scaler would be needed for a complete independent replay.

### 26. Did DDPG fail as an algorithm?

This specific implementation underperformed on one split and one seed. The simulator, prediction timing, position sizing and asset selection are confounded. This evidence cannot isolate an algorithm effect.

### 27. What would you change first?

I would compute next-period wealth using tradable returns, keep the fixed-action test and compare with this baseline. Then I would introduce scheduled decisions with turnover costs as a separate experiment. I would use a validation period before checking a new test window.

### 28. What would make a stronger production case?

I would need point-in-time universes, causal features, execution lags, transaction costs, stress tests, position limits, paper trading and monitoring. My first operational checks would flag stale prices, unexpected ticker order, invalid actions and extreme concentration.

## Three demonstrations for a technical interview

1. Open the dashboard and switch from 2024 to 2026. Explain what the starting value of 100 represents in each window.
2. Open the [allocation table](../results/allocation.csv). Show why two apparently identical 99.84% values differ at higher precision.
3. Open Cells 18, 32 and 46 in the [executed notebook](../notebooks/Executed.ipynb). Derive the bound on the simulator's wealth multiplier and show how the test calculation differs.
