# Archived DDPG-only study

[Archive overview](../../README.md) · [Original technical report](https://github.com/Aditya-1912/Dynamic-Asset-Allocation-using-DDPG/blob/ae5154045d332b7743456e436f7da8e291e209bb/docs/REPORT.md) · [Current research](../../../README.md)

The notebook recorded 487 common closes from **12 March 2024 through 27 February 2026**. Each series starts at one. The first return uses the change between the first two closes, leaving 486 observations.

Download the [original Colab export](ddpg_results.zip) for all ten files listed below and in the notebook figures section. The [model checkpoint](ddpg_five_stocks.zip) is also available separately. The QuantStats diagnostics come from Cell 50 of the [executed notebook](../notebooks/Executed.ipynb).

| Data | Interpretation |
|---|---|
| [performance.csv](performance.csv) | Three portfolios × four headline metrics. Percentage columns use 100 for 100%. |
| [allocation.csv](allocation.csv) | Five raw action coefficients, normalized action percentages and starting capital percentages. |
| [growth.csv](growth.csv) | Cumulative growth factors. A value of 0.85 represents 85 for each 100 initially invested. |
| [returns.csv](returns.csv) | Daily changes in decimal units. A value of 0.01 represents 1%. |
| [training_statistics.csv](training_statistics.csv) | Annualized mean and sample volatility of intraday percentage changes. Overnight changes are excluded. |
| [run_config.json](run_config.json) | Ticker order, exclusive test cutoff, environment settings and library versions recorded by the notebook. |
| [ddpg_five_stocks.zip](ddpg_five_stocks.zip) | Stable-Baselines3 checkpoint. The dashboard and verifier do not deserialize its model weights. |

## Figures exported by the notebook

[Training risk and return](training_risk_return.png) · [Portfolio growth and drawdowns](performance.png) · [Action and capital shares](allocation.png)

## QuantStats diagnostics

[Full table and five largest drawdowns](quantstats/metrics.txt) · [Executed notebook, Cell 50](../notebooks/Executed.ipynb)

These figures compare the fixed-action series with the NIFTY 50. The three-way comparison including equal weight appears in Cell 48.

| Topic | Saved charts |
|---|---|
| Growth | [Cumulative](quantstats/01.png) · [Log scale](quantstats/02.png) · [Volatility matched](quantstats/03.png) |
| Distribution | [Yearly returns](quantstats/04.png) · [Monthly distribution](quantstats/05.png) · [Daily cumulative sum](quantstats/06.png) |
| Rolling risk | [Beta](quantstats/07.png) · [Volatility](quantstats/08.png) · [Sharpe](quantstats/09.png) · [Sortino](quantstats/10.png) |
| Drawdowns | [Five deepest stretches](quantstats/11.png) · [Underwater plot](quantstats/12.png) |
| Calendar | [Monthly returns](quantstats/13.png) · [Return quantiles](quantstats/14.png) |

The heatmap displays zeros outside the observed calendar. January and February 2024 and March through December 2026 contain no sample returns. The 2024 and 2026 yearly figures cover only part of each year. Use the compounded growth series for total return. Adding daily returns gives a different figure.

The files in this directory come from one run. The ten top-level exported artifacts retain their original bytes. The QuantStats subdirectory contains Cell 50's table text and image data. The [file manifest](../SHA256SUMS) covers the archived evidence.
