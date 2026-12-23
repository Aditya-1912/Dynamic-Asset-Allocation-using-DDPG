# Model card · Five-stock DDPG

[Overview](../README.md) · [Checkpoint](../results/ddpg_five_stocks.zip) · [Run configuration](../results/run_config.json)

## Intended use

This checkpoint supports research on continuous actions and the consequences of portfolio construction choices. The experiment used a historical sample, one seed and a fixed decision for evaluation. It provides no live trading signal or position-sizing recommendation.

## Model interface

| Property | Saved configuration |
|---|---|
| Algorithm | Stable-Baselines3 2.7.1 DDPG, PyTorch, CPU, MLP policy |
| Input | 10 values. Five min–max scaled adjusted closes, then five current allocations |
| Output | Five continuous values in [0, 1] before portfolio normalization |
| Ticker order | RELIANCE.NS, HDFCBANK.NS, INFY.NS, SUNPHARMA.NS, ITC.NS |
| Actor hidden units | 128, 128 |
| Critic hidden units | 400, 300. One critic |
| Optimizer settings | Learning rate 0.001, batch size 256 |
| Replay and targets | Capacity 1,000,000 transitions, 100 learning-start steps, discount 0.99, target coefficient 0.005 |
| Exploration | Gaussian action noise with initial standard deviation 0.1 |
| Training | Seed 42, 5,000 environment steps, initial balance 10,000 |
| Evaluation | One deterministic prediction after resetting the simulator to the first training observation |

The wrapper updates its stored noise setting after learning. There is no gradual decay during the recorded 5,000-step call. PPO appears in the wrapper as an unused alternative.

## Inputs and outcomes

The training set covers 4,063 shared trading dates from 17 September 2007 to 11 March 2024. At reset, allocations are 20% each. The initial observation and the checkpoint produced the raw vector in [Cell 32](../notebooks/Executed.ipynb). The portfolio began with 99.8374% of its value in Infosys, lost 14.37% and reached a maximum drawdown of 34.28%. The benchmarks both finished above their starting values.

## Deployment limits

- The simulator rewards changes in wealth computed from current scaled price levels. Its wealth multiplier cannot exceed one in exact arithmetic.
- The test uses fixed coefficients on adjusted closes. Exposure drifts as prices change.
- Five stocks selected after the historical period introduce selection and survivorship risk. The protocol omits fees, taxes, slippage and market impact.
- The checkpoint omits the original fitted scaler and raw Yahoo history. A replay requires the source observations in the same order and scale. Archive those inputs in future runs.
- Stable-Baselines3 archives can contain serialized Python objects. Only load a trusted checkpoint in a controlled environment. The offline audit reads metadata without executing the policy.

See the [technical report](REPORT.md) for the reward equations, benchmark assumptions and proposed follow-up experiments.
