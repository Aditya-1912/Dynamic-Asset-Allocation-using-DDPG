# Earlier fixed-action experiments

[Current weekly study](../README.md) · [Weekly versus fixed results](../results/fixed_vs_weekly.csv)

These experiments predicted once from a reset training observation, then held constant coefficients on adjusted prices. Their gross returns have different economic assumptions from the weekly study.

| Run | DDPG | SAC | PPO | Files |
|---|---:|---:|---:|---|
| Original DDPG-only Colab run | −14.37% | — | — | [Clean](ddpg/notebooks/Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb) · [Executed](ddpg/notebooks/Executed.ipynb) · [Results ZIP](ddpg/results/ddpg_results.zip) · [Results gallery](ddpg/results/README.md) |
| Three-model Colab rerun | −13.69% | +6.92% | +0.72% | [Notebook](fixed-action/Dynamic_Asset_Allocation_DDPG_SAC_PPO.ipynb) · [Original ZIP](fixed-action/ddpg_sac_ppo_results.zip) · [Table](../results/original_performance.csv) |

The second run supplies the exact adjusted prices and original benchmark series used in the new study. The first run does not contain a complete stock price snapshot. The available files do not establish the precise reason its DDPG result differs.

The first run’s [study brief](ddpg/reports/DDPG-Study.pdf), [interview guide](ddpg/reports/Interview-Guide.pdf), [checkpoint](ddpg/results/ddpg_five_stocks.zip), [evidence hashes](ddpg/SHA256SUMS) and dashboard images belong to that historical version only. The [original Git commit](https://github.com/Aditya-1912/Dynamic-Asset-Allocation-using-DDPG/tree/ae5154045d332b7743456e436f7da8e291e209bb) preserves the complete earlier dashboard, source, tests, documentation and environment files.
