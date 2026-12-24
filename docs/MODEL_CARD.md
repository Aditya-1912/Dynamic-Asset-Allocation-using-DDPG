# Model card · Weekly equity allocation

[Research report](REPORT.md) · [Settings](../results/settings.json) · [Model archive](../results/weekly_allocation_results.zip) · [Executed notebook](../notebooks/Executed.ipynb)

## Intended use

Compare weekly long-only portfolio construction methods for five selected NSE companies. The study uses historical adjusted prices, fractional shares and a simplified cost model. The checkpoints are research artifacts. They provide no live execution guarantees.

## Contract

| Element | Value |
|---|---|
| Ticker order | RELIANCE.NS, HDFCBANK.NS, INFY.NS, SUNPHARMA.NS, ITC.NS |
| Observation | 30 float32 values supplied through the previous observed close |
| First 20 | Five log changes per horizon, in horizon order 1, 5, 21 and 63 sessions, then ticker order within each horizon |
| Next five | Rolling 21-session sample volatility of daily log changes by ticker |
| Last five | Portfolio weights after drift through the signal close, initially zeros for cash |
| Scaling | Divide log changes by 0.02 times the square root of the horizon and volatility by 0.02, then apply tanh. Leave current weights in fractions. |
| Action | Five continuous scores bounded by −1 and +1 |
| Transformation | Exponentiate twice each score, scale proportionally to a total of one and cap targets at 0.30. Cell 06 implements the constrained mapping. |
| Objective | Maximize discounted rewards equal to 100 times the log of each net holding-period growth factor |
| Inference | Use deterministic actions. Convert each seed’s output to weights separately and average the three targets before execution. |

The next observation uses holdings drifted to the session before the next execution. A previous target can exceed 30% after drift. The order quantities use contemporaneous execution prices to achieve the percentages that were determined earlier. This assumes a close-price execution mechanism with fractional trading.

## Training specification

All 27 CPU fits use Stable-Baselines3 2.7.1 with PyTorch 2.8.0, Gymnasium 1.2.3, two 64-unit hidden layers, learning rate 0.0003, discount 0.99, 50,000 transitions and ten vectorized environments. Each environment draws a contiguous 104-week segment from the available training calendar. Seeds are 42, 73 and 101. These overlapping samples reuse the same price history.

| Model | Training details |
|---|---|
| DDPG | One critic, deterministic actor, Gaussian exploration with standard deviation 0.15 |
| SAC | Two critics, stochastic actor, automatic entropy tuning |
| DDPG and SAC | Replay capacity 50,000, warm-up 500 transitions, minibatches of 128, target coefficient 0.005, one gradient update for every ten collected transitions after warm-up |
| PPO | Rollouts of 100 steps across ten environments, batch size 250, up to five epochs, GAE coefficient 0.95, clip 0.2, target KL 0.03 |

This comparison fixes transitions and input data. The methods have different optimization workloads. The replay buffer is not part of the inference checkpoint.

## Limits and safety

The universe is retrospective. The periods share training data, the historical comparison was previously reviewed, and costs exclude taxes, liquidity constraints and nonlinear price impact. Individual DDPG performance ranged from −11.70% to +7.42% in the last window. Averaging weights reduces dependence on a particular initialization without eliminating uncertainty.

Only load checkpoints from trusted sources. Stable-Baselines3 model archives can contain serialized Python objects. The dashboard reads the CSVs and the verifier checks checkpoint metadata without deserializing weights. The notebook loads only checkpoints it created in its own training session.
