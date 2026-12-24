# Weekly study results

[Overview](../README.md) · [Technical report](../docs/REPORT.md) · [Verification](../docs/AUDIT.md) · [Complete ZIP](weekly_allocation_results.zip)

The [49-file export](weekly_allocation_results.zip) contains 27 model ZIPs, 16 CSV tables, three charts, [settings](settings.json), [notes](study_notes.txt) and an internal checksum manifest. Every non-model output except that internal manifest is also available here. The [repository checksums](../SHA256SUMS) cover the packaged export.

## Evidence map

| Question | Saved output |
|---|---|
| What happened in the March 2024–February 2026 window? | [Performance](performance.csv) · [Daily growth](growth.csv) · [Returns](daily_returns.csv) · [Drawdowns](drawdowns.csv) |
| Was the advantage stable? | [All windows](all_windows.csv) · [Validation gaps](validation.csv) · [2018–2020 growth](validation_1_growth.csv) · [2021–March 2024 growth](validation_2_growth.csv) |
| What did individual policies achieve? | [27 individual seed runs](individual_seeds.csv) |
| What did each portfolio trade? | [5,978 ledger rows](execution_log.csv) · [Trading activity](activity.csv) · [Adjusted closing prices](adjusted_prices.csv) |
| How did fees affect results? | [0, 10 and 25 basis points](cost_sensitivity.csv) |
| Which fixed-action run supplied the data? | [Original performance](original_performance.csv) · [Original growth](original_growth.csv) · [Protocol comparison](fixed_vs_weekly.csv) · [Archives](../archive/README.md) |

Growth factors start at one. Daily returns, drawdowns, weights and fee fractions are decimal values. Summary percentage columns use 100 for 100%. Gross traded volume includes buys, sales and entry from cash. Blank index cost fields mean that no trading-cost model was applied to the index.

Each row in the ledger describes one holding interval. Filter by `window`, `strategy` and `seed`. The label `combined` identifies an account that trades the mean of three seed targets or a benchmark account. Signal dates precede execution dates. A buy-and-hold ledger row after the first interval records the drifted position with zero new exposure.

## Charts

![Daily portfolio growth and drawdowns](growth_drawdown.png)

![Weekly targets for three allocation policies](weekly_weights.png)

![Differences in cumulative returns against weekly equal weights](benchmark_gaps.png)

## Checkpoints

The ZIP contains `{window}_{algorithm}_seed{seed}.zip` for each combination of `validation_1`, `validation_2` and `historical`, each of DDPG, SAC and PPO, and seeds 42, 73 and 101. The combined strategy needs all three checkpoints for the chosen window and algorithm. See the [model card](../docs/MODEL_CARD.md) before using them.
