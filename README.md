# Dynamic Asset Allocation with DDPG

**Five Indian equities · 4,063 training sessions · 486 test returns · Two benchmarks**

[Study brief (PDF)](reports/DDPG-Study.pdf) · [Technical report](docs/REPORT.md) · [Executed notebook](notebooks/Executed.ipynb) · [Results gallery](results/README.md) · [Interview guide (PDF)](reports/Interview-Guide.pdf)

**Downloads** · [Full repository (ZIP)](https://github.com/Aditya-1912/Dynamic-Asset-Allocation-using-DDPG/archive/refs/heads/main.zip) · [Original Colab results (ZIP)](results/ddpg_results.zip) · [Trained DDPG model (ZIP)](results/ddpg_five_stocks.zip)

**How did a five-stock portfolio end up behaving like a single-stock investment?** A Deep Deterministic Policy Gradient (DDPG) agent produced a portfolio with **99.84% of its starting value in Infosys**. It led both benchmarks by December 2024. Fourteen months later, an initial 100 was worth **85.63**, against **112.73** in the NIFTY 50.

**When does the agent choose the allocation?** During training it can change allocations at every step. For the historical test, the notebook asks the trained agent for one action and holds the resulting basket. The results measure that single decision.

## Results at a glance

**12 March 2024 to 27 February 2026** · All three portfolios start at 100 on the same trading date.

| Portfolio | Total return | Annualized vol. | Sharpe | Max drawdown | Final value |
|:---|---:|---:|---:|---:|---:|
| **DDPG · fixed action** | **−14.37%** | **24.60%** | **−0.204** | **−34.28%** | **85.63** |
| NIFTY 50 | +12.73% | 12.98% | 0.544 | −15.77% | 112.73 |
| Equal capital | +0.82% | 12.31% | 0.096 | −16.14% | 100.82 |

![The DDPG basket peaks near 128 in December 2024, then falls below both benchmarks. The lower panel shows drawdowns from each portfolio’s own peak.](results/performance.png)

DDPG finished **27.10 percentage points behind the NIFTY 50** and **15.19 points behind equal capital**. The second gap is especially useful because both portfolios had access to the same five stocks. The equal-capital portfolio finished slightly above its starting value with about half the volatility.

[Check the metrics](results/performance.csv) · [Inspect daily growth](results/growth.csv) · [Compare all 24 months](#24-monthly-and-annual-results) · [Run the dashboard](#run-the-project)

## Guide to the project

The numbered steps follow the [52 executed code cells](notebooks/Executed.ipynb). Cell numbers refer to the notebook, while step numbers group related calculations.

| Steps | Topic | Question |
|:---|:---|:---|
| 01–03 | [Experiment design](#experiment-design) | What decision does the agent make, and which dates can it see? |
| 04–06 | [Market data](#market-data) | Which returns describe the stocks and which prices enter the model? |
| 07–09 | [Portfolio environment](#portfolio-environment) | How does an action change weights, wealth and reward? |
| 10–13 | [Learning with DDPG](#learning-with-ddpg) | How do the actor, critic, replay buffer and targets work together? |
| 14–16 | [Training run](#training-run) | What did the agent see and do over 5,000 steps? |
| 17–20 | [Historical test](#historical-test) | How does a single prediction turn into a portfolio? |
| 21–24 | [Performance analysis](#performance-analysis) | How are the returns, drawdowns and risk measures calculated? |
| 25 | [Exports and reports](#exports-and-reports) | Which files support each finding? |

[Research limits](#research-limits-and-next-experiments) · [Setup](#run-the-project) · [Interview preparation](#interview-preparation) · [Abbreviations](#abbreviations) · [References](#references)

## Experiment design

### 01. Define the investment decision

The task is to choose how much exposure to take in five equities. A discrete choice such as “buy Infosys” leaves the position size unspecified. A continuous action gives each stock its own numerical component, so the policy can express anything from a broad mix to a single dominant holding.

DDPG uses an **actor** to propose the action and a **critic** to estimate the discounted reward that follows. The simulator supplies the learning signal. The historical test separately measures what an investor would have earned from the resulting price basket.

```mermaid
flowchart TD
    A["Five stocks · adjusted closes"] --> B["Scale training prices"]
    B --> C["Train DDPG · 5,000 steps"]
    C --> D["Reset and predict once"]
    A --> G["Test prices · 2024–26"]
    G --> F["Fixed DDPG basket"]
    D --> F
    G --> H["Equal initial capital"]
    I["NIFTY 50 closes"] --> J["Match dates and rebase"]
    F --> J
    H --> J
    J --> K["487 closes · 486 returns"]
    classDef policy fill:#DDF2EC,stroke:#08776B,color:#13443E
    classDef reference fill:#FCEBDD,stroke:#B95D1D,color:#703710
    classDef result fill:#193654,stroke:#193654,color:#FFFFFF
    class C,D,F policy
    class I,H reference
    class K result
```

The test prices enter the valuation of the two stock portfolios. The model has already made its choice by that point.

### 02. Fix the investment universe

**Cells 01–02.** The notebook installs its dependencies and sets the ticker order, random seed, dates and output directory. The order is part of the model interface. Reordering the columns after training would assign the learned coefficients to different companies.

| Position | Yahoo Finance symbol | Company | Business exposure |
|---:|:---|:---|:---|
| 1 | `RELIANCE.NS` | Reliance Industries | Energy, retail and telecommunications |
| 2 | `HDFCBANK.NS` | HDFC Bank | Banking |
| 3 | `INFY.NS` | Infosys | IT services |
| 4 | `SUNPHARMA.NS` | Sun Pharmaceutical Industries | Pharmaceuticals |
| 5 | `ITC.NS` | ITC | Consumer goods and other businesses |

The NIFTY 50 (`^NSEI`) supplies a broad domestic market comparison. It stays outside the five-dimensional action space. The second benchmark starts with 20% of capital in each company, which helps separate the effect of the allocation from the choice of stocks.

### 03. Separate training and evaluation in time

**Cells 02–04.** The downloader requests daily prices from Yahoo Finance with `auto_adjust=True`. It retries failed requests and displays sample rows for inspection. The notebook preserves chronological order throughout the split.

| Sample | First date | Last date | Observations |
|:---|:---|:---|---:|
| Shared training history | 17 Sep 2007 | 11 Mar 2024 | 4,063 sessions |
| Test history for each stock | 12 Mar 2024 | 27 Feb 2026 | 488 closes |
| Test history shared with the index | 12 Mar 2024 | 27 Feb 2026 | 487 closes |
| Changes between matched closes | 13 Mar 2024 | 27 Feb 2026 | 486 returns |

The download cutoff is **28 February 2026, exclusive**. The first matched close establishes the starting value. The following close supplies the first measurable return, which explains the one-day difference between the growth chart and the QuantStats report.

## Market data

### 04. Construct the intraday series

**Cells 05–10.** For stock $i$ on session $t$, the notebook calculates the percentage change from adjusted open $O$ to adjusted close $C$.

```math
u_{i,t}=100\frac{C_{i,t}-O_{i,t}}{O_{i,t}}
```

The notebook keeps `Close` and `Change`, flattens the column labels returned by the data provider and moves the date into a regular column. A stock that closes at 102 after opening at 100 records a 2% intraday gain, regardless of the previous close. This is why an overnight price gap has no effect on the statistic.

### 05. Establish a common calendar

**Cells 11–14.** The notebook converts dates to a common type, inspects missing values and trims the five tables to their overlapping date range. It uses the latest starting date and the earliest ending date. Resetting row numbers makes the tables easier to inspect.

Matching the endpoints alone cannot detect a missing session in the middle. Cells 21–23 later join on dates and check that the closing-price matrix and the intraday matrix use the same index. This prevents one stock’s Tuesday quote from being paired with another stock’s Wednesday quote.

### 06. Compare training risk and return

**Cells 15–17.** The column named `Daily Return` copies the open-to-close percentage change. With 252 trading days per year, the notebook annualizes its arithmetic mean and sample standard deviation.

```math
\mu_{i,\mathrm{ann}}=252\,\bar u_i
\qquad
\sigma_{i,\mathrm{ann}}=\sqrt{252}\,s(u_i)
```

| Stock | Annualized intraday mean | Annualized intraday volatility |
|:---|---:|---:|
| Reliance Industries | −22.60% | 29.79% |
| HDFC Bank | +1.70% | 26.38% |
| Infosys | +2.72% | 25.19% |
| Sun Pharma | −12.17% | 29.91% |
| ITC | −12.62% | 26.07% |

![Training-period scatter plot with annualized intraday volatility on the horizontal axis and annualized intraday mean on the vertical axis. Infosys has the lowest measured volatility and highest mean.](results/training_risk_return.png)

Infosys sits at the top left of this [descriptive comparison](results/training_statistics.csv). The policy receives scaled closing prices and current weights. Neither column of this table enters its observation, so the ranking alone cannot explain the allocation.

## Portfolio environment

### 07. Describe what the agent observes

**Cell 18.** The custom Gym class `TradingEnv` defines the interaction as a Markov decision process (MDP). On reset it returns to the first training date, sets simulated wealth to 10,000 and allocates 20% to each stock.

| Component | Implementation |
|:---|:---|
| Observation $s_t$ | Five scaled closes followed by five current weights |
| Action $a_t$ | Five continuous values bounded between 0 and 1 |
| Transition | Apply the allocation, update wealth and advance one row |
| Reward $r_t$ | Change in simulated wealth over the step |
| Episode end | The final training row supplies the terminal observation |

```math
s_t=[x_{1,t},\ldots,x_{5,t},w_{1,t-1},\ldots,w_{5,t-1}]
```

There is a limitation to this MDP formulation. The reward depends on current wealth, yet the ten inputs omit wealth. Two histories with identical visible inputs could produce different reward magnitudes for the same action.

### 08. Turn an action into long-only weights

**Cell 18 · `_normalize_action`.** The environment clips each component and divides by the sum. It rejects an all-zero vector because there is no way to normalize it.

```math
b_{i,t}=\min(1,\max(0,a_{i,t})),\qquad
w_{i,t}=\frac{b_{i,t}}{\sum_{j=1}^{5}b_{j,t}}
```

For example, `[0.1, 0, 0.3, 0.1, 0]` sums to 0.5 and becomes `[0.2, 0, 0.6, 0.2, 0]`. After normalization all weights are nonnegative and sum to one. The environment has no cash position, short selling or limit on the share held in one company.

### 09. Inspect the reward before interpreting it

**Cell 18 · `_calculate_portfolio_value` and `step`.** Let $V_t$ denote simulated wealth and $x_t$ the current vector of scaled closing prices. The code applies the action before advancing to the next row.

```math
V_{t+1}=V_t\,w_t^\top x_t
\qquad
r_t=V_{t+1}-V_t=V_t(w_t^\top x_t-1)
```

Because every scaled price lies in $[0,1]$ and the weights sum to one, their weighted average also lies in $[0,1]$. In exact arithmetic, **training wealth can only stay flat or fall**. As wealth shrinks, the absolute rewards can become very small even when the agent changes its allocation substantially.

> **A first-step check.** Cell 25 prints the first scaled row as `[0.0723, 0.0228, 0.0335, 0.0046, 0.0132]`. If the agent chose 20% per stock, the multiplier would be approximately 0.02928. The simulated balance would drop from 10,000 to 292.80 in one step. This calculation illustrates the rule using rounded inputs. The notebook does not log that hypothetical first action.

This finding explains why a rising test curve can coexist with declining training wealth. The [historical test](#historical-test) values a basket of adjusted prices with a different formula. The training reward alone cannot establish why the actor favored Infosys.

## Learning with DDPG

### 10. Build the actor and critic

**Cells 19–20.** The notebook seeds Python, NumPy and PyTorch and uses one CPU thread. The `DRLAgent` wrapper selects the Stable-Baselines3 implementation of DDPG. Its multilayer perceptrons use different hidden-layer widths for selecting actions and evaluating them.

![The actor maps 10 inputs through two layers of 128 units to 5 outputs. The critic combines observation and action into 15 inputs and uses 400 and 300 hidden units to estimate one Q value.](assets/ddpg-architecture.svg)

The actor $\mu_\theta(s)$ proposes five components. Stable-Baselines3 converts its internal action scale to the environment’s bounds. The critic $Q_\phi(s,a)$ estimates the discounted reward for choosing an action in a given state and following the policy thereafter. The quantity it learns depends directly on the simulator’s reward definition.

### 11. Collect experience and sample it again

**Cells 20 and 30.** DDPG is an off-policy algorithm. It can use transitions collected by earlier versions of the policy. After an initial random exploration period, the actor supplies actions with Gaussian noise for exploration. Deterministic inference later omits that noise.

```mermaid
flowchart TD
    A["Explore in the simulator"] --> B["Store each transition in replay"]
    B -->|"After 100 steps"| C["Sample 256 transitions"]
    C --> D["Compute Bellman targets"]
    T["Target actor and critic"] --> D
    D --> E["Fit the critic"]
    E --> F["Update the actor"]
    F -->|"Soft update"| T
    F -->|"Next decision"| A
    F -->|"At 5,000 steps"| G["Save checkpoint"]
    classDef policy fill:#DDF2EC,stroke:#08776B,color:#13443E
    classDef targets fill:#FCEBDD,stroke:#B95D1D,color:#703710
    classDef result fill:#193654,stroke:#193654,color:#FFFFFF
    class A,E,F policy
    class D,T targets
    class G result
```

The first 100 steps fill the buffer without updating the networks. After that, the replay buffer breaks up the sequence of consecutive trading dates when sampling a batch. Its capacity is one million transitions. Only 5,000 environment steps were collected here, and the same historical dates can appear more than once.

### 12. Calculate the learning targets

**Cell 20 · Stable-Baselines3 internals.** DDPG seeks a policy with a high expected sum of discounted rewards. The discount factor $\gamma$ controls how much later rewards count.

```math
J(\theta)=\mathbb{E}_{\mu_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_t\right]
```

For a transition $j$ in a batch of size $B$, let $d_j$ be one at a terminal transition and zero otherwise. The target actor proposes the next action and the target critic estimates its value. The terminal flag removes the future term at the end of an episode.

```math
y_j=r_j+\gamma(1-d_j)Q_{\phi'}\left(s_{j+1},\mu_{\theta'}(s_{j+1})\right)
```

The **critic** minimizes the mean squared error between its estimate and the target. The **actor** minimizes the negative of the critic’s estimate for its own proposed actions.

```math
\begin{aligned}
L_{\mathrm{critic}}(\phi)&=\frac{1}{B}\sum_{j=1}^B\left(Q_\phi(s_j,a_j)-y_j\right)^2\\
L_{\mathrm{actor}}(\theta)&=-\frac{1}{B}\sum_{j=1}^B Q_\phi(s_j,\mu_\theta(s_j))
\end{aligned}
```

Each target network moves gradually toward the corresponding live network. For either set of parameters $\psi$, the soft update is

```math
\psi'\leftarrow(1-\tau)\psi'+\tau\psi
```

With $\tau=0.005$, each update retains 99.5% of the previous target parameters and gives 0.5% weight to the latest live parameters.

### 13. Record the training settings

The [model card](docs/MODEL_CARD.md), [run configuration](results/run_config.json) and [checkpoint](results/ddpg_five_stocks.zip) document the explicit settings and library defaults for this run.

| Setting | Recorded value | Role |
|:---|:---|:---|
| Algorithm and device | DDPG · CPU · seed 42 | Identifies the run |
| Learning rate | 0.001 | Controls optimizer step size |
| Discount factor | 0.99 | Weights future rewards |
| Target update coefficient | 0.005 | Smooths the learning targets |
| Learning starts | 100 steps | Collects transitions before optimization |
| Replay capacity | 1,000,000 | Sets the maximum number of stored transitions |
| Batch size | 256 | Samples transitions for each optimization batch |
| Gaussian noise | Standard deviation 0.1 | Perturbs actions on the library’s internal scale |
| Training budget | 5,000 steps | Counts simulator transitions across episodes |

The wrapper changes its stored noise setting **after** `learn()` returns. The recorded training call therefore has no gradual noise decay. The wrapper also supports PPO, but this study trained only DDPG.

## Training run

### 14. Assemble the model inputs

**Cells 21–24.** After checking for missing values, the notebook creates separate aligned matrices for intraday changes and adjusted closes. It fits a min–max scaler to each closing-price column over the training period $\mathcal{T}$.

```math
x_{i,t}=\frac{C_{i,t}-\min_{u\in\mathcal{T}} C_{i,u}}
{\max_{u\in\mathcal{T}} C_{i,u}-\min_{u\in\mathcal{T}} C_{i,u}}
```

A value of 0.8 places a close 80% of the way from that stock’s training minimum to its maximum. It says nothing about the return since yesterday. The scaler excludes the test period but uses the whole training window. A historical simulation that requires strictly past information at each training date would need a rolling or expanding transformation.

### 15. Check the inputs and initialize the agent

**Cells 25–29.** Assertions check ticker order, finite values, increasing and unique dates, the training cutoff and the scaled range. The notebook displays each stock’s fitted price range, records package versions and checks the observation and action dimensions.

The input matrix has **4,063 rows × 5 price columns**. At each step the environment appends the five current allocations. This accounts for the ten values the actor receives and makes the first observation easy to reconstruct from the printed row and equal initial weights.

### 16. Train, inspect and save

**Cells 30–31.** The first episode uses 4,062 transitions because the final row supplies the terminal observation. The environment resets and the remaining 938 steps complete the 5,000-step budget.

| First episode step | Reliance | HDFC Bank | Infosys | Sun Pharma | ITC |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1.25% | 0.00% | 98.75% | 0.00% | 0.00% |
| 2,000 | 3.87% | 1.47% | 93.29% | 1.37% | 0.00% |
| 3,000 | 2.40% | 0.00% | 48.80% | 48.80% | 0.00% |
| 4,000 | 31.42% | 0.00% | 34.13% | 34.45% | 0.00% |
| 4,062 | 32.04% | 0.00% | 32.45% | 32.45% | 3.06% |

These snapshots from [Cell 30](notebooks/Executed.ipynb) show that training allocations changed. The final row belongs to the end of the first episode. Another 938 steps, a checkpoint save and reload, and a reset separate it from the decision used in the test.

## Historical test

### 17. Make one deterministic prediction

**Cells 32–33.** These two lines fix the meaning of the entire backtest.

```python
observation = env.reset()
action = agent.act(observation)
```

The reset returns the **first training observation from 17 September 2007** with equal initial holdings. The trained policy predicts once from that observation. It never receives a sequence of 2024–2026 test states. The historical prices used to value its decision enter in the following cells.

### 18. Prepare unseen prices

**Cells 34–45.** The notebook downloads the five test histories, repeats the column cleanup and checks for duplicate, unordered or out-of-range dates. The price table uses a date index, positive closes and the exact ticker order of the action vector.

The test tables also contain intraday changes. The valuation in Cell 46 uses their adjusted closing prices. No further network updates occur during this stage.

### 19. Convert coefficients to capital and value the basket

**Cells 46–47 and 51.** Let $a_i$ be the raw coefficient for stock $i$ and $P_{i,t}$ its adjusted test close. Two different percentages appear in the [allocation export](results/allocation.csv). The first normalizes the model output. The second measures the fraction of portfolio value in each company at the first common close.

```math
p_i=\frac{a_i}{\sum_j a_j}
\qquad
v_{i,0}=\frac{a_iP_{i,0}}{\sum_j a_jP_{j,0}}
```

| Stock | Raw action | Initial close (₹) | Action share | Initial capital |
|:---|---:|---:|---:|---:|
| Reliance | 0.0016232431 | 1,457.84 | 0.16206% | 0.16259% |
| HDFC Bank | 0 | 698.78 | 0% | 0% |
| **Infosys** | **1** | **1,453.12** | **99.83792%** | **99.83739%** |
| Sun Pharma | 1.78814 × 10⁻⁷ | 1,550.52 | 0.000018% | 0.000019% |
| ITC | 0 | 352.46 | 0% | 0% |

![Two bars per stock compare normalized actions with starting portfolio value. Infosys accounts for about 99.84% on either basis.](results/allocation.png)

For example, Reliance contributes about $0.00162324\times1{,}457.84\approx2.37$ units of basket value and Infosys contributes about 1,453.12. Dividing each contribution by their combined value, including the tiny Sun Pharma position, gives the starting capital percentages.

The Herfindahl–Hirschman Index (HHI) measures concentration. Its reciprocal gives the number of equally sized holdings that would have the same concentration.

```math
\mathrm{HHI}=\sum_{i=1}^{5}v_{i,0}^2=0.996753
\qquad
N_{\mathrm{eff}}=\frac{1}{\mathrm{HHI}}\approx1.003
```

Equal capital in all five names would give an effective count of 5. The DDPG basket has almost the same concentration as a single-stock investment. Its growth factor is

```math
G_t^{\mathrm{DDPG}}=\frac{\sum_i a_i P_{i,t}}{\sum_i a_i P_{i,0}}
```

Multiplying every coefficient by the same positive constant cancels in this ratio. **The coefficients stay fixed while the capital shares drift with prices.** Holding these coefficients does not rebalance the portfolio back to its initial percentages.

### 20. Build the two benchmarks

**Cell 47.** The notebook joins stock prices, basket value and index closes on common dates before computing returns. Write $I_t$ for the NIFTY 50 close. Both benchmark growth factors start at one.

```math
G_t^{\mathrm{NIFTY}}=\frac{I_t}{I_0}
\qquad
G_t^{\mathrm{equal}}=\frac{1}{5}\sum_{i=1}^{5}\frac{P_{i,t}}{P_{i,0}}
```

Each stock in the equal-capital benchmark receives the same initial investment. Its weight can drift afterward. A daily average of the five daily stock returns would represent a different strategy that resets exposures to 20% every day.

The NIFTY 50 is a **price index**. Adjusted stock prices can reflect distributions that the index excludes. A total-return index would improve comparability in a follow-up study.

## Performance analysis

### 21. Recalculate the headline metrics

**Cells 48–49.** Every column in [growth.csv](results/growth.csv) starts at one. Each row in [returns.csv](results/returns.csv) is a decimal change between two consecutive common closes. A value of 0.01 therefore represents a gain of 1%.

```math
R_t=\frac{G_t}{G_{t-1}}-1
\qquad
R_{\mathrm{total}}=\prod_{t=1}^{n}(1+R_t)-1=\frac{G_n}{G_0}-1
```

For $n=486$ returns, the notebook uses the sample standard deviation $s_R$, 252 sessions per year and a risk-free rate of zero. The annualized Sharpe ratio divides mean excess return by its volatility, using the same time scale for both.

```math
\sigma_{\mathrm{ann}}=\sqrt{252}\,s_R
\qquad
\mathrm{Sharpe}=\sqrt{252}\,\frac{\bar R}{s_R}
```

The compound annual growth rate (CAGR) expresses the realized growth factor as an annual rate. Under the trading-day convention used here,

```math
\mathrm{CAGR}=\left(\frac{G_n}{G_0}\right)^{252/n}-1
```

For DDPG, growth of roughly 0.8563 implies a cumulative loss of 14.37% and an annualized loss of 7.73%. These percentages describe the same path over different horizons.

### 22. Trace the drawdown

A drawdown measures how far a portfolio has fallen below its own previous high. The deepest drawdown can be much larger than the loss measured from the beginning of the test.

```math
D_t=\frac{G_t}{\max_{0\leq u\leq t}G_u}-1
\qquad
\mathrm{MDD}=\min_t D_t
```

| Date | DDPG value per 100 | What happened |
|:---|---:|:---|
| 12 Mar 2024 | 100.00 | First matched close |
| 13 Dec 2024 | 127.83 | Highest value in the observed window |
| 30 Jan 2026 | 108.04 | Last January close, still above the starting value |
| 24 Feb 2026 | 84.02 | Deepest drawdown, 34.28% below the peak |
| 27 Feb 2026 | 85.63 | End of the test, with the peak still unrecovered |

The [QuantStats drawdown table](results/quantstats/metrics.txt) starts the decline on 16 December 2024. That was the first trading session **below** the 13 December high. The last date in the report is the sample boundary, so it cannot establish a recovery date.

### 23. Examine rolling risk

**Cell 50.** QuantStats compares DDPG with the NIFTY 50. The equal-capital benchmark appears in the three-way comparison in Cell 48. This distinction matters when reading the [14 diagnostic charts](results/README.md#quantstats-diagnostics).

| Statistic | DDPG | NIFTY 50 | Interpretation |
|:---|---:|---:|:---|
| CAGR | −7.73% | +6.41% | Annualized compounded growth |
| Sortino ratio | −0.29 | 0.78 | Excess return relative to downside deviation |
| Best day | +7.91% | +3.82% | Largest gain between matched closes |
| Worst day | −7.25% | −5.93% | Largest loss between matched closes |

![Six-month rolling volatility of the DDPG basket and NIFTY 50 over the matched test period.](results/quantstats/08.png)

The DDPG basket had a **beta of 0.91** to the index, even though its total volatility was almost twice as high. The daily return correlation was only **0.479**. Beta measures how returns move with the index, so it can miss substantial company-specific variation.

```math
\beta=\frac{\mathrm{Cov}(R_{\mathrm{DDPG}},R_{\mathrm{NIFTY}})}
{\mathrm{Var}(R_{\mathrm{NIFTY}})}
=\rho\,\frac{\sigma_{\mathrm{DDPG}}}{\sigma_{\mathrm{NIFTY}}}
```

Substituting the observed numbers gives $0.479\times24.60/12.98\approx0.91$. The drawdown reflects risks that a market beta alone cannot capture.

[Rolling beta](results/quantstats/07.png) · [Rolling Sharpe](results/quantstats/09.png) · [Rolling Sortino](results/quantstats/10.png) · [Underwater chart](results/quantstats/12.png) · [Return quantiles](results/quantstats/14.png)

### 24. Monthly and annual results

The table compounds the observed daily returns within each calendar period. Each new year uses the preceding year’s final close as its base when available. Only 2025 covers a full calendar year.

| Observed period | DDPG | NIFTY 50 | Equal capital |
|:---|---:|---:|---:|
| 12 Mar – 31 Dec 2024 | +20.18% | +5.86% | +13.45% |
| Full year 2025 | −11.49% | +10.51% | +0.85% |
| Jan – 27 Feb 2026 | −19.50% | −3.64% | −11.88% |

![Monthly returns for all three portfolios from March 2024 through February 2026. DDPG gained 19.20% in July 2024 and lost 20.74% in February 2026.](assets/monthly-returns.svg)

DDPG beat **both** benchmarks in **11 of 24** observed months. Its best month, July 2024, returned 19.20%. In February 2026 it lost **20.74%**, compared with losses of **0.56%** for the index and **3.66%** for equal capital. That final month took the basket from 108.04 to 85.63. Counting winning months alone hides the size of the losses.

<details>
<summary>Recreate the monthly comparison from the daily CSV</summary>

Run this from the repository root with the dashboard dependencies installed. It includes only months with observed returns.

```python
import pandas as pd

daily = pd.read_csv("results/returns.csv", index_col="Date", parse_dates=True)
monthly = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
benchmarks = monthly[["NIFTY 50", "Equal weight"]]
wins = monthly["DDPG"] > benchmarks.max(axis=1)

print((monthly * 100).round(2))
print(f"DDPG beat both benchmarks in {wins.sum()} of {len(monthly)} months.")
```

</details>

## Exports and reports

### 25. Preserve the evidence

**Cell 52.** The notebook creates [`ddpg_results.zip`](results/ddpg_results.zip) containing five CSVs, three PNGs, the run configuration and the model checkpoint. The executed notebook preserves the additional QuantStats output. The repository makes each file accessible separately.

| To investigate | Start here | Supporting evidence |
|:---|:---|:---|
| Research question and findings | [Two-page study (PDF)](reports/DDPG-Study.pdf) | [Full technical report](docs/REPORT.md) |
| The allocation decision | [Model card](docs/MODEL_CARD.md) | [Raw action and initial capital](results/allocation.csv) |
| Performance and risk | [Three-portfolio comparison](results/performance.csv) | [Growth factors](results/growth.csv) · [Returns](results/returns.csv) |
| Training and inference | [Executed notebook](notebooks/Executed.ipynb) | [Configuration](results/run_config.json) · [Model archive](results/ddpg_five_stocks.zip) |
| Diagnostics | [Results index and 17 notebook figures](results/README.md) | [QuantStats table](results/quantstats/metrics.txt) |
| Reproducibility | [Verification record](docs/AUDIT.md) | [28 file checksums](SHA256SUMS) · [Verification code](portfolio/verify.py) |

The offline verifier recomputes the 12 headline metrics from the saved series and checks the notebooks, exported files and checkpoint metadata. The export omits the original quote snapshot and fitted scaler. Those omissions limit exact reconstruction from a new data download, even with the same seed.

## Research limits and next experiments

The strongest conclusion from this run is that a nearly single-stock basket trailed both benchmarks over one observed period. A single seed, five retrospectively selected companies and one split cannot establish whether DDPG generally improves portfolio allocation. The historical test also omits costs, taxes, slippage and market impact.

A useful next experiment would change one part of the simulator at a time. First, apply the chosen weights to the **following period’s returns**. A candidate wealth equation, with $c_t$ expressed as a fraction of wealth, is

```math
V_{t+1}^{\mathrm{new}}=V_t^{\mathrm{new}}\left(1+w_t^\top R_{t+1}-c_t\right)
```

This equation is a proposal for a future run. For the initial comparison, set $c_t=0$ and keep the original test protocol. This isolates the change in the reward calculation.

| Research question | Controlled comparison | Measure |
|:---|:---|:---|
| Does the reward affect concentration? | Scaled levels versus next-period returns, same fixed-action test | Reward magnitudes, largest exposure and effective holdings |
| Does rebalancing help? | One frozen policy evaluated once versus on a schedule, with decisions made before execution | Turnover, costs and net excess return |
| Would an exposure limit help? | Unconstrained allocations versus a prespecified maximum weight | Concentration, volatility and drawdown |
| Does the finding persist? | Paired seeds across walk-forward splits and historically eligible stock lists | Distribution of differences from each benchmark |

The current test period has already informed these questions. Reserve a later, untouched period for the final comparison and use validation data for model selection. See the [research report](docs/REPORT.md) for the proposed controls.

## Run the project

### Explore the saved study locally

The Streamlit dashboard reads the archived series. Once the dependencies are installed, analysis works offline without downloading prices or loading the model. Use Python 3.12 and a GitHub account with access to this repository.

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

For Windows PowerShell, see the [platform-specific commands](docs/REPRODUCE.md#windows-powershell). The [GitHub Actions workflow](.github/workflows/verify.yml) runs the verifier and tests on pushes to `main` and on pull requests.

Open [localhost:8501](http://localhost:8501) and follow the reversal in three steps.

1. Under **Performance**, compare the full window with 2024 and 2026. Each view recalculates returns over its selected dates.
2. Switch to **Drawdown**. Each window uses its own running peak, so a shorter window can show a smaller decline.
3. Open **Concentration** and compare action shares with starting value shares. Use **Run details** to check the model settings.

<details>
<summary>View the dashboard and concentration screens</summary>

![Streamlit performance dashboard with benchmark comparison and growth chart.](assets/dashboard.png)

![Concentration dashboard showing the difference between action components and starting capital.](assets/concentration.png)

</details>

### Repeat training or check a new export

1. Download the [clean notebook](notebooks/Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb) and upload it to [Google Colab](https://colab.research.google.com/). Select a CPU runtime with internet access.
2. Inspect Cell 02 and use **Runtime → Run all**. For comparison with this study, preserve the stock order, dates, seed and training budget.
3. Check the input matrix in Cell 25, the step count in Cell 30, the action in Cell 32 and the performance table in Cell 48.
4. After Cell 52 prints `Saved 10 files in ddpg_results.zip`, download the ZIP from the Files panel. Also use **File → Download → Download .ipynb** to keep the displayed output and QuantStats figures.
5. Extract the new archive into a separate directory. From the repository root, point the verifier at the directory containing the new `growth.csv`.

```bash
python -m portfolio.verify --export /path/to/extracted/ddpg_results
```

A fresh export can pass consistency checks with different realized returns. Data revisions and package versions can affect a rerun. The [reproduction guide](docs/REPRODUCE.md) covers local Jupyter, [missing ZIP downloads](docs/REPRODUCE.md#if-the-zip-is-missing) and checkpoint handling. Only load a model archive from a trusted source.

### Repository map

| Path | Contents |
|:---|:---|
| [`notebooks/`](notebooks/) | Clean rerun notebook and the complete executed study |
| [`results/`](results/) | Daily series, tables, model checkpoint and QuantStats output |
| [`portfolio/`](portfolio/) | Independent calculations, date alignment and verification |
| [`app.py`](app.py) · [`assets/`](assets/) | Interactive dashboard, screenshots, network diagram and monthly comparison |
| [`docs/`](docs/) · [`reports/`](reports/) | Research, model and interview documentation in Markdown and PDF |
| [`tests/`](tests/) | Analysis and dashboard tests |
| [`requirements.txt`](requirements.txt) · [`requirements-notebook.txt`](requirements-notebook.txt) | Separate dependencies for offline analysis and notebook training |

## Interview preparation

**How can the project be called dynamic when the test uses one allocation?** The training environment accepts a new action at every step. The historical evaluation calls the trained policy once. A claim about the value of dynamic rebalancing would require repeated predictions on correctly timed observations.

**Why compare against equal capital as well as the NIFTY 50?** The index tests the outcome against a broader market alternative. Equal capital holds the same five names, so it is a more direct comparison for the allocation decision.

**What would you investigate first?** The reward. A multiplier bounded by one prevents simulated wealth from growing. A controlled comparison with next-period returns would show whether changing that rule alters the learned exposures.

[All 28 questions and answers](docs/INTERVIEW.md) · [Printable interview guide](reports/Interview-Guide.pdf) · [20-second and 60-second explanations](docs/INTERVIEW.md#a-20-second-explanation) · [Résumé examples](docs/RESUME.md)

## Abbreviations

| Term | Meaning | Use in this study |
|:---|:---|:---|
| RL | Reinforcement learning | Learning from actions and rewards |
| DDPG | Deep Deterministic Policy Gradient | Continuous-action actor–critic algorithm |
| MDP | Markov decision process | Framework for states, actions, transitions and rewards |
| MLP | Multilayer perceptron | Feedforward network used by the actor and critic |
| ReLU | Rectified linear unit | Hidden-layer activation function |
| SB3 | Stable-Baselines3 | Library that implements DDPG |
| PPO | Proximal Policy Optimization | Alternative in the wrapper, unused in this run |
| NSE | National Stock Exchange of India | Exchange for the five selected equities |
| INR | Indian rupee | Unit for quoted stock prices |
| HHI | Herfindahl–Hirschman Index | Sum of squared capital shares |
| CAGR | Compound annual growth rate | Equivalent annual compounded return |
| MDD | Maximum drawdown | Deepest decline from a prior peak |

## References

- Lillicrap et al., [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971) · Original algorithm and learning objectives.
- [Stable-Baselines3 DDPG](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ddpg.html) · Implementation and hyperparameter defaults.
- [yfinance download](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) · [scikit-learn MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html) · [QuantStats](https://github.com/ranaroussi/quantstats) · Data access, preprocessing and risk analysis.
- [Abhijit Solanki’s dynamic asset allocation project](https://github.com/abhijitsolanki/Dynamic_Asset_Allocation_using_Deep_Reinforcement_Learning) · Related work. All numerical findings above come from the five-stock run archived in this repository.

[Back to results](#results-at-a-glance) · [Project guide](#guide-to-the-project)

*This historical study is for research and education. It provides no investment recommendation.*
