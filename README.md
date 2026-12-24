# Dynamic asset allocation with DDPG, SAC and PPO

**Five NSE equities · 27 training runs · 103 weekly decisions · 486 daily returns**

[Research brief (PDF)](reports/Weekly-Study.pdf) · [Technical report](docs/REPORT.md) · [Executed notebook](notebooks/Executed.ipynb) · [Results gallery](results/README.md) · [30 interview questions](docs/INTERVIEW.md)

**Downloads** · [Runnable notebook](notebooks/Dynamic_Asset_Allocation_v2_DDPG_SAC_PPO.ipynb) · [Results and 27 checkpoints (ZIP)](results/weekly_allocation_results.zip) · [Full project (ZIP)](https://github.com/Aditya-1912/Dynamic-Asset-Allocation-using-DDPG/archive/refs/heads/main.zip) · [Interview guide (PDF)](reports/Interview-Guide.pdf)

**Can a weekly allocation policy beat equal weights after paying to trade?** During the historical comparison, PPO earned **6.92%** after fees. That was **4.75 percentage points ahead** of weekly equal weights and **5.81 points behind** the NIFTY 50. Its lead over equal weights changed sign across the earlier validation periods.

The experiment tests three reinforcement learning algorithms on the same five stocks. Each week, a policy observes the portfolio and recent price changes, chooses target percentages and pays to move from its current positions to those targets. The study records every decision so that readers can reconstruct the result from prices, trades and fees.

## Results at a glance

**12 March 2024 through 27 February 2026** · 487 matched closes · 100 initial units

| Portfolio | Total return | Annual vol. | Sharpe | Max drawdown | Final value |
|:---|---:|---:|---:|---:|---:|
| DDPG | −1.42% | 13.04% | 0.008 | −17.85% | 98.58 |
| SAC | +3.45% | 12.78% | 0.201 | −16.34% | 103.45 |
| **PPO** | **+6.92%** | **12.54%** | **0.339** | **−15.27%** | **106.92** |
| Weekly equal | +2.17% | 12.45% | 0.151 | −16.10% | 102.17 |
| Buy and hold | +0.72% | 12.31% | 0.092 | −16.14% | 100.72 |
| NIFTY 50 | +12.73% | 12.98% | 0.544 | −15.77% | 112.73 |

![Growth of 100 and daily drawdowns for three weekly policies, two same-stock benchmarks and the NIFTY 50](results/growth_drawdown.png)

The stock portfolios pay 10 basis points per unit bought or sold. Each learned portfolio trades the average of three seed-specific target vectors. The NIFTY 50 is a gross price index. Its dividend treatment differs from the adjusted stock series.

The project had already examined this period during the [earlier fixed-action experiments](archive/README.md). Treat the table as historical evidence. A later, untouched period would be needed to confirm the result.

[Performance table](results/performance.csv) · [Daily returns](results/daily_returns.csv) · [Trade ledger](results/execution_log.csv) · [Costs](results/cost_sensitivity.csv) · [Audit](docs/AUDIT.md)

## Reading guide

The 25 steps below follow the [19 executable cells](notebooks/Executed.ipynb). The notebook contains its own frozen market-data snapshot and can be run in Google Colab.

| Steps | Notebook cells | Topic |
|:---|:---|:---|
| 01–04 | 01–03 | [Study design](#study-design) |
| 05–08 | 04–05 | [Signals and trading calendar](#signals-and-trading-calendar) |
| 09–12 | 06–08 | [Portfolio accounting](#portfolio-accounting) |
| 13–16 | 09–10 | [Learning algorithms](#learning-algorithms) |
| 17–20 | 11–13 | [Historical simulation](#historical-simulation) |
| 21–24 | 14–18 | [Evidence and interpretation](#evidence-and-interpretation) |
| 25 | 19 | [Export and verify](#export-and-verify) |

[Run the project](#run-the-project) · [Repository map](#repository-map) · [Interview preparation](#interview-preparation) · [Abbreviations](#abbreviations) · [References](#references)

## Study design

### 01. Define a weekly decision

The policy chooses how to split a fully invested portfolio among five companies. A continuous action allows the model to express a position size for every company. In the earlier implementation, a single action after reset determined the entire test basket. The current policy makes a new decision at the beginning of each observed week and at the start of an evaluation period.

```mermaid
flowchart TD
  A["Frozen adjusted closes"] --> B["Build trailing features"]
  B --> C["Expanding training history"]
  C --> D["DDPG · SAC · PPO"]
  D --> E["Three frozen actors per algorithm"]
  E --> F["Weekly portfolio and fees"]
  A --> G["Weekly equal and buy and hold"]
  F --> H["Compare daily values and risk"]
  G --> H
  I["NIFTY 50 · final window"] --> H
  H --> J["Inspect orders, costs and seed variation"]
  classDef rl fill:#DDF2EC,stroke:#08776B,color:#13443E
  classDef bench fill:#FCEBDD,stroke:#B95D1D,color:#703710
  classDef last fill:#193654,stroke:#193654,color:#FFFFFF
  class D,E,F rl
  class I,G bench
  class J last
```

### 02. Hold the investment universe constant

The ticker order is part of the network interface. With a changed column order, an otherwise valid prediction could send capital to the wrong company.

| Position | Symbol | Company | Exposure |
|---:|:---|:---|:---|
| 1 | `RELIANCE.NS` | Reliance Industries | Energy, retail and telecommunications |
| 2 | `HDFCBANK.NS` | HDFC Bank | Banking |
| 3 | `INFY.NS` | Infosys | IT services |
| 4 | `SUNPHARMA.NS` | Sun Pharmaceutical Industries | Pharmaceuticals |
| 5 | `ITC.NS` | ITC | Consumer goods and other businesses |

The index `^NSEI` is a reference series. The models cannot invest in it. The choice of companies was retrospective, which introduces selection and survivorship risk.

### 03. Choose a training budget

**Cells 01–02.** The full setting trains three algorithms with seeds 42, 73 and 101 in three chronological windows. Each fit collects 50,000 transitions, giving 27 fits and 1.35 million simulated interactions. Much of the historical data is reused. A larger interaction count does not create additional trading history.

A short `QUICK = True` option checks the training and export pipeline using one seed and 1,000 steps. The [published results](results/weekly_allocation_results.zip) use full mode.

### 04. Freeze the inputs

**Cell 03.** The clean notebook embeds four CSVs from the [three-model Colab export](archive/fixed-action/ddpg_sac_ppo_results.zip). It checks the snapshot hash, stock order, date uniqueness, positive prices and the prior equal-weight series. The last check is useful because the old basket can be reconstructed directly from its five adjusted close columns.

| Input | Dates | Size |
|:---|:---|---:|
| Pre-comparison adjusted closes | 17 Sep 2007 – 11 Mar 2024 | 4,063 rows |
| Historical comparison closes | 12 Mar 2024 – 27 Feb 2026 | 487 rows |
| Daily changes between comparison closes | 13 Mar 2024 – 27 Feb 2026 | 486 returns |

The [expanded prices](results/adjusted_prices.csv) cover all 4,550 dates. The saved benchmark history is used only for comparison. The notebook needs no live price download.

## Signals and trading calendar

### 05. Measure trailing price changes

**Cell 04.** For adjusted close $P_{i,t}$ and horizon $h$, the model uses log price changes over one, five, 21 and 63 sessions.

```math
m_{i,t}^{(h)}=\log P_{i,t}-\log P_{i,t-h}
\qquad h\in\{1,5,21,63\}
```

The features measure recent price direction over several horizons. The first 63 observations supply history before the first usable signal. The longest horizon is approximately a quarter of a trading year.

### 06. Add volatility and bound the signals

The volatility feature is the rolling sample standard deviation of 21 one-day log returns. A fixed scale of 0.02 and the hyperbolic tangent keep the features bounded.

```math
x_{i,t}^{(h)}=\tanh\left(\frac{m_{i,t}^{(h)}}{0.02\sqrt h}\right)
\qquad
v_{i,t}=\tanh\left(\frac{\sigma_{i,t}^{(21)}}{0.02}\right)
```

The constants are modeling choices. No future sample high or low is needed. The notebook recomputes the features on the initial history alone and checks that adding later data leaves those earlier values unchanged.

### 07. Append the current portfolio

The state has 30 float32 values. Twenty describe price changes, five describe volatility and five record the current capital shares. The policy can therefore distinguish two portfolios with the same market signals but different costs to reach a proposed allocation.

```math
s_t=[x^{(1)}_{t-1},x^{(5)}_{t-1},x^{(21)}_{t-1},x^{(63)}_{t-1},v_{t-1},w^{\mathrm{signal}}_{t-1}]
```

The initial stock weights are zero because the account starts in cash. Later weights reflect price drift through the signal close. The policy receives neither the execution close nor future holding-period returns.

### 08. Expand the training history

**Cell 05.** The first evaluation starts in 2018. The next two fits expand the available training history. Each policy stays frozen during its evaluation.

| Window | Last training close | Evaluation dates | Decisions per portfolio |
|:---|:---|:---|---:|
| Validation 1 | 29 Dec 2017 | 1 Jan 2018 – 31 Dec 2020 | 157 |
| Validation 2 | 31 Dec 2020 | 1 Jan 2021 – 11 Mar 2024 | 167 |
| Historical comparison | 11 Mar 2024 | 12 Mar 2024 – 27 Feb 2026 | 103 |

The first observed session of each week is an execution date. Holidays shift the date automatically. Each window starts in cash, so the three paths are separate experiments. The last available close marks the final value without a liquidation order.

## Portfolio accounting

### 09. Map a network output to valid weights

**Cell 06.** The network emits five scores. Exponentiation converts clipped scores into positive preferences. A common scale factor fills the budget while keeping each target at 30% or less.

```math
b_i=\exp(2\,\mathrm{clip}(a_i,-1,1)),\qquad
w_i=\min(0.30,\lambda b_i),\qquad \sum_i w_i=1
```

When a stock reaches the cap, the remaining names share the residual capital proportionally to their preferences. Five equal scores give 20% each. A stock can rise above 30% between trades because its price moves relative to the rest of the portfolio.

### 10. Separate observation, execution and reward

**Cells 06–07.** Consider the first PPO order of the historical comparison.

| Date | Event | What happens |
|:---|:---|:---|
| 11 Mar 2024 | Signal | Each frozen actor observes the last available features and an empty account. |
| 12 Mar 2024 | Execution | The portfolio enters at adjusted closes and incurs a fee of 0.10 per 100. |
| 15 Mar 2024 | Next signal | The actors observe the holdings after price drift through Friday’s close. |
| 18 Mar 2024 | Next execution | The previous basket finishes the interval down about 0.51% including entry cost. The next targets take effect. |

The initial combined PPO weights were 16.94% Reliance, 29.47% HDFC Bank, 17.57% Infosys, 19.04% Sun Pharma and 16.98% ITC. Each percentage represents capital exposure. The simulator assumes fractional shares and the ability to execute target percentages at the close.

### 11. Charge for changes in exposure

Let $w_t^-$ be the capital shares after drifting to the execution close, immediately before the order. Gross traded value as a fraction of wealth is the sum of absolute weight changes.

```math
q_t=\sum_i |w_{i,t}-w^-_{i,t}|
\qquad
c=10/10{,}000=0.001
```

Moving 10% from Reliance into HDFC Bank means a 10% sale and a 10% purchase. The charged volume is 20% and the cost is 0.02% of wealth. Entry from cash has volume one. The rates are assumptions. Taxes, lot size constraints, nonlinear price impact and detailed exchange fees remain outside the model.

### 12. Reward the return earned after the trade

For an order at close $t$ held until close $u$, the portfolio growth factor includes trading costs and the subsequent price relatives.

```math
G_{t,u}=(1-cq_t)\sum_i w_{i,t}\frac{P_{i,u}}{P_{i,t}}
\qquad
r_t=100\log G_{t,u}
```

With unchanged prices and no fee, the reward is zero. If every stock gains 10% and the portfolio pays only the entry cost, growth is 1.0989. A loss produces a negative reward. The earlier simulator multiplied wealth by scaled price levels bounded by one, which prevented simulated gains.

**Cell 08** verifies the action bounds, budget, signal timing, price changes, entry fee and Gymnasium interface before training.

## Learning algorithms

### 13. Compare three approaches to continuous control

**Cell 09.** The networks share two hidden layers of 64 units each, a learning rate of 0.0003 and a weekly discount factor of 0.99. Their learning objectives differ. All three interact with the same simulator and follow the same trading constraints.

```mermaid
flowchart TD
    S["30 inputs · market signals and current holdings"] --> A["DDPG"]
    S --> B["SAC"]
    S --> C["PPO"]
    A --> D["Deterministic actor and one critic"]
    B --> E["Entropy objective and two critics"]
    C --> F["Clipped updates and value estimates"]
    D --> G["Five action scores per actor"]
    E --> G
    F --> G
    G --> H["Cap and normalize each target"]
    H --> I["Average three seeds within each algorithm"]
    classDef learning fill:#DDF2EC,stroke:#08776B,color:#13443E
    classDef result fill:#193654,stroke:#193654,color:#FFFFFF
    class A,B,C learning
    class I result
```

All three algorithms produce their own combined portfolios. No portfolio averages the three algorithms together.

### 14. Train DDPG with an actor and critic

Deep Deterministic Policy Gradient learns an actor that proposes an action and a critic that estimates its discounted reward. During training, Gaussian exploration noise has standard deviation 0.15. Let $d$ indicate a terminal transition. With target networks marked by primes, the critic’s Bellman target is

```math
y=r+\gamma(1-d)\,Q_{\phi'}(s',\mu_{\theta'}(s'))
```

The critic minimizes squared prediction error. The actor moves toward actions its critic scores more highly.

```math
L_Q=\mathbb{E}[(Q_\phi(s,a)-y)^2]
\qquad L_{\mu}=-\mathbb{E}[Q_\phi(s,\mu_\theta(s))]
```

### 15. Train SAC with an entropy objective

Soft Actor-Critic uses a stochastic actor and two critics. Its objective includes a reward for maintaining exploration. The entropy coefficient is tuned automatically.

```math
J(\pi)=\mathbb{E}\left[\sum_t\gamma^t
\left(r_t+\alpha\,\mathcal H(\pi(\cdot\mid s_t))\right)\right]
```

The critic target uses the lower of two target value estimates. DDPG and SAC both use replay capacity 50,000, 500 warm-up transitions, batch size 128 and target update coefficient 0.005. After warm-up, one vectorized step collects ten transitions per gradient update.

### 16. Train PPO with recent rollouts

Proximal Policy Optimization compares the likelihood of an action under the updated policy with its likelihood under the previous policy. Its clipped objective reduces the incentive to move that ratio too far in one update.

```math
\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
```

```math
L^{\mathrm{clip}}=\mathbb{E}\left[\min\left(\rho_t A_t,
\mathrm{clip}(\rho_t,0.8,1.2)A_t\right)\right]
```

The advantage estimate $A_t$ measures performance relative to a learned baseline. PPO uses 100 steps across ten environments per rollout, batches of 250, up to five epochs, generalized advantage estimation coefficient 0.95 and target KL divergence 0.03.

**Cell 10** trains on randomly located 104-week segments. Each fit saves its checkpoint. See the [model card](docs/MODEL_CARD.md) for the full interface and assumptions.

## Historical simulation

### 17. Combine policies before trading

**Cells 11–13.** Each algorithm has a separate deterministic evaluation for each seed. For the combined account, the three actors see the same current portfolio. The simulator converts their actions to valid weights before averaging.

```math
\bar w_t=\frac{w_t^{(42)}+w_t^{(73)}+w_t^{(101)}}{3}
```

The mean target stays inside the position cap. Averaging proposed weights can also cancel trades. The combined account has its own changing holdings and fee history, so averaging three final returns would give a different result.

![Weekly targets for DDPG, SAC and PPO showing the mix of the five companies over 103 decisions](results/weekly_weights.png)

### 18. Mark the holdings to market

If a portfolio has value $V_t$ before trading, the simulator allocates the remaining capital after fees to fractional shares. For a later close $v$ through the next execution date,

```math
n_{i,t}=\frac{V_t(1-cq_t)w_{i,t}}{P_{i,t}}
\qquad
V_v=\sum_i n_{i,t}P_{i,v}
```

The number of shares stays fixed during that interval. Each trade fee enters the next observed daily return. The independent [verifier](portfolio/verify.py) reconstructs units from the order ledger and prices, then checks the resulting curves, volumes and charges.

### 19. Use benchmarks that answer different questions

| Comparator | Construction | Question |
|:---|:---|:---|
| Weekly equal | Target 20% per stock at each execution and pay the same costs | Does the policy add value beyond a simple rebalancing rule? |
| Buy and hold | Invest 20% per name once, pay entry costs and let weights drift | Was trading worth the cost? |
| NIFTY 50 | Rebase the archived price index to 100 | How did the five-stock strategy compare with the broader market? |

The price index excludes dividends, while adjusted stock prices can reflect distributions. A matched total-return index and realistic execution assumptions would strengthen the comparison. Only the final period has a saved NIFTY 50 series.

### 20. Calculate comparable return and risk metrics

The portfolio starts with 100 immediately before the first order. Daily returns use consecutive values. The compound annual growth rate (CAGR) uses 252 sessions per year and $n$ observed daily returns.

```math
R_t=\frac{V_t}{V_{t-1}}-1,\qquad
R_{\mathrm{total}}=\frac{V_n}{V_0}-1,\qquad
\mathrm{CAGR}=\left(\frac{V_n}{V_0}\right)^{252/n}-1
```

Sample standard deviation $s_R$ measures daily variability. The risk-free rate is zero in this study.

```math
\sigma_{\mathrm{annual}}=\sqrt{252}\,s_R
\qquad
\mathrm{Sharpe}=\sqrt{252}\,\frac{\bar R}{s_R}
```

Maximum drawdown compares each portfolio with its own previous high. PPO’s deepest decline ran from the 27 September 2024 peak to the 7 April 2025 trough.

```math
D_t=\frac{V_t}{\max_{0\leq u\leq t}V_u}-1
\qquad
\mathrm{MDD}=\min_t D_t
```

## Evidence and interpretation

### 21. Check whether the advantage persists

**Cells 14 and 18.** Each number below is a cumulative return within the specified window. The periods have different lengths. The chart expresses the gaps relative to weekly equal weights in percentage points.

| Period | DDPG | SAC | PPO | Weekly equal | Buy and hold |
|:---|---:|---:|---:|---:|---:|
| 2018–2020 | +47.45% | +70.60% | +65.94% | +67.00% | +67.81% |
| Jan 2021 – 11 Mar 2024 | +64.69% | +76.05% | +78.59% | +78.06% | +80.15% |
| 12 Mar 2024 – 27 Feb 2026 | −1.42% | +3.45% | +6.92% | +2.17% | +0.72% |

![Cumulative returns relative to weekly equal capital, with DDPG trailing in each of three windows and PPO changing from a deficit to a lead](results/benchmark_gaps.png)

SAC led the first window. Buy and hold led the second. In the last window PPO led the five-stock portfolios. The NIFTY 50 performed better than any of them. A claim of persistent superiority would need stronger evidence.

### 22. Inspect random seed variation

The [individual runs](results/individual_seeds.csv) show the range of historical outcomes from changing the random seed. The final column is the portfolio formed by averaging target weights before each order.

| Policy | Seed 42 | Seed 73 | Seed 101 | Combined |
|:---|---:|---:|---:|---:|
| DDPG | −11.70% | −2.59% | +7.42% | −1.42% |
| SAC | +1.43% | +6.04% | +0.05% | +3.45% |
| PPO | +6.84% | +7.26% | +5.07% | +6.92% |

DDPG’s outcome varied by more than 19 percentage points. PPO’s three seeds were all positive in this period. They share one market path, so their spread describes training variability and cannot quantify the full uncertainty of future returns.

### 23. Stress test transaction costs

**Cell 15.** Replay the same sequence of orders with alternative costs. Because fees are proportional and account wealth is absent from the policy input, this isolates the cost of executing those targets. The policies are kept frozen.

| Strategy | 0 bps | 10 bps | 25 bps |
|:---|---:|---:|---:|
| DDPG | +1.41% | −1.42% | −5.51% |
| SAC | +5.99% | +3.45% | −0.26% |
| PPO | +8.42% | +6.92% | +4.71% |
| Weekly equal | +2.45% | +2.17% | +1.75% |
| Buy and hold | +0.82% | +0.72% | +0.57% |

DDPG traded an average of 26.73% of wealth per order after entry. PPO traded 12.66%. At the central assumption, fees were enough to bring DDPG below break-even. See [activity](results/activity.csv) and [cost sensitivity](results/cost_sensitivity.csv).

### 24. Locate the reversal in calendar time

**Cells 16–17.** PPO led the index during the 2024 portion. The index gained more in 2025 and lost less during the sharp decline in early 2026. Period returns include the first move from the previous year-end when available.

| Observed dates | DDPG | SAC | PPO | Weekly equal | Buy and hold | NIFTY 50 |
|:---|---:|---:|---:|---:|---:|---:|
| 12 Mar – Dec 2024 | +10.38% | +15.87% | +16.96% | +13.18% | +13.34% | +5.86% |
| Full year 2025 | +2.66% | +2.76% | +3.81% | +2.53% | +0.85% | +10.51% |
| Jan – 27 Feb 2026 | −13.00% | −13.12% | −11.94% | −11.96% | −11.88% | −3.64% |

<details>
<summary>View the 24 observed months for all six portfolios</summary>

![Monthly compounded returns across the six series. March 2024 is partial. July 2024 was PPO’s best month, January 2026 its worst.](assets/monthly-returns.svg)

PPO beat weekly equal weights in 18 of 24 observed months. Reproduce the monthly table from the archived decimal returns using pandas.

```python
import pandas as pd

r = pd.read_csv("results/daily_returns.csv", index_col="Date", parse_dates=True)
monthly = (1 + r).groupby(r.index.to_period("M")).prod() - 1
print((100 * monthly).round(2))
print((monthly.PPO > monthly["Weekly equal"]).sum())
```

</details>

## Export and verify

### 25. Preserve the entire study

**Cell 19.** The [results ZIP](results/weekly_allocation_results.zip) contains 27 Stable-Baselines3 checkpoints, 16 CSVs, three charts, settings, study notes and a checksum manifest. The [results index](results/README.md) maps each conclusion to the relevant evidence.

The ledger contains **5,978 holding-period records**. There are nine individual seed portfolios, three combined portfolios and two same-stock controls per window. Those 14 accounts each contribute 157, 167 and 103 records respectively across the three windows. Some records involve no trade, particularly for buy and hold.

The [offline audit](docs/AUDIT.md) reconstructs the portfolio paths, checks the timelines and compares the recorded metrics. It reads checkpoint metadata without executing model weights.

## Run the project

### Explore the saved results

Use Python 3.12. Once dependencies are installed, the verifier and dashboard work offline.

```bash
git clone https://github.com/Aditya-1912/Dynamic-Asset-Allocation-using-DDPG.git
cd Dynamic-Asset-Allocation-using-DDPG
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m portfolio.verify
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Compare 2024 with 2026 in **Performance**, inspect the changing targets in **Weekly weights**, and check all three periods in **Validation & costs**. The **Study files** tab provides downloadable reports and data.

<details>
<summary>Preview the dashboard</summary>

![Dashboard comparing the historical returns, growth and risk metrics of all six portfolios](assets/dashboard.png)

![Weekly weights view for the combined PPO policy](assets/weekly-weights.png)

</details>

### Train the models

1. Upload the [clean notebook](notebooks/Dynamic_Asset_Allocation_v2_DDPG_SAC_PPO.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Choose a CPU runtime and leave `QUICK = False` in Cell 02 for the full comparison.
3. Select **Runtime → Run all**. Cell 10 trains the policies. Cells 13–18 report the results.
4. Download `weekly_allocation_results.zip` after Cell 19. Save the executed notebook separately before disconnecting.
5. Check the downloaded archive using `python -m portfolio.verify --export /path/to/weekly_allocation_results.zip`.

The [reproduction guide](docs/REPRODUCE.md) covers Windows, local Jupyter, reruns and quick checks. The [GitHub Actions workflow](.github/workflows/verify.yml) runs the evidence checks and regression tests on pushes to main and pull requests.

## Repository map

| Location | Content |
|:---|:---|
| [Notebooks](notebooks/) | Clean and executed weekly study with embedded data |
| [Results](results/README.md) | Historical inputs, metrics, order ledger, charts and packaged checkpoints |
| [Portfolio analysis](portfolio/) · [Tests](tests/) | Independent accounting, integrity checks and regression tests |
| [Dashboard](app.py) · [Visuals](assets/) | Local exploration, screenshots and monthly table |
| [Study brief](reports/Weekly-Study.pdf) · [Research report](docs/REPORT.md) | Summary, assumptions, interpretation and limitations |
| [Model card](docs/MODEL_CARD.md) · [Audit](docs/AUDIT.md) | Policy inputs, training settings and verification scope |
| [Earlier experiments](archive/README.md) | Original DDPG-only run and three-model fixed-action comparison |

## Interview preparation

**Why did the project change?** The old reward could never produce simulated wealth growth under its constraints. The new environment measures what the portfolio earns after each order and checks its own accounting against an independent reconstruction.

**Did the model outperform?** PPO beat the weekly equal-capital portfolio during the historical comparison. The NIFTY 50 gained more. The observed advantage over weekly equal weights varied across earlier periods.

**What would improve the evidence?** Lock the protocol, select companies by historical eligibility, use a total-return benchmark and incorporate execution slippage. Evaluate on a later untouched window.

[30 questions and answers](docs/INTERVIEW.md) · [Printable guide](reports/Interview-Guide.pdf) · [20-second and 60-second summaries](docs/INTERVIEW.md#a-20-second-explanation) · [Résumé bullets](docs/RESUME.md)

## Abbreviations

| Term | Expansion | Role |
|:---|:---|:---|
| RL | Reinforcement learning | Learning from market states, actions and rewards |
| DDPG | Deep Deterministic Policy Gradient | Deterministic actor with a critic |
| SAC | Soft Actor-Critic | Entropy-regularized actor and two critics |
| PPO | Proximal Policy Optimization | Policy updates from recent rollouts |
| SB3 | Stable-Baselines3 | Learning library |
| GAE | Generalized advantage estimation | Estimates PPO’s improvement over a baseline |
| KL | Kullback–Leibler divergence | Measures policy change during PPO updates |
| NAV | Net asset value | Portfolio wealth after accounting for costs |
| bps | Basis points | One basis point is 0.01% of traded value |
| CAGR | Compound annual growth rate | Equivalent annual compounded growth |
| MDD | Maximum drawdown | Largest decline from a previous peak |
| NSE | National Stock Exchange of India | Exchange for the five stocks |

## References

- Lillicrap et al., [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971)
- Haarnoja et al., [Soft Actor-Critic](https://arxiv.org/abs/1801.01290)
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3 2.7.1](https://stable-baselines3.readthedocs.io/en/v2.7.1/) · [Gymnasium environment API](https://gymnasium.farama.org/api/env/) · [Original price downloader](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
- Related project by [Abhijit Solanki](https://github.com/abhijitsolanki/Dynamic_Asset_Allocation_using_Deep_Reinforcement_Learning). The figures in this repository come from the archived five-stock experiments.

[Back to results](#results-at-a-glance) · [Reading guide](#reading-guide)

*Historical research for education. No live investment recommendation is provided.*
