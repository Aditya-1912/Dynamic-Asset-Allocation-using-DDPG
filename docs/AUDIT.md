# Verification record

[Study brief](../reports/DDPG-Study.pdf) · [Evidence index](../results/README.md) · [Verifier source](../portfolio/verify.py)

## What was checked

The reference is the five-stock Colab execution with seed 42. The earlier mixed-asset output and the historical figures from the related GitHub project are outside this run.

| Check | Finding |
|:---|:---|
| Notebook identity | The rerun and executed notebooks have matching sources across 113 cells after trimming surrounding whitespace. The clean copy contains no outputs. |
| Execution | 52 code cells ran in sequence from 1 to 52. No output has type `error`. The original warnings remain visible. |
| Model metadata | The checkpoint records 5,000 timesteps, seed 42, actor widths 128/128 and critic widths 400/300. The audit reads JSON metadata and checks archive integrity. |
| Observation dates | Cell 22 reports 4,063 shared training sessions. Cell 47 reports 487 matched test closes. The return index equals the growth index without its first date. |
| Allocation | Cell 32 matches the saved five raw action values. Multiplying them by Cell 45's rounded first closes reproduces the exported starting shares within rounding tolerance. |
| Growth and returns | The largest absolute discrepancy between successive growth ratios minus one and the daily CSV is below 1e−12 in decimal units. |
| Headline table | Independent pandas calculations agree with all 12 exported metrics to within 1e−8. Cell 48 agrees at the displayed precision. |
| QuantStats | The 14 diagnostic PNGs are byte-for-byte copies of the images stored in Cell 50. The metrics text comes from the same output. |
| Archive | [SHA256SUMS](../SHA256SUMS) covers 28 files including both notebooks, the [original Colab ZIP](../results/ddpg_results.zip), its ten individual files, the QuantStats text and 14 extracted figures. |

## Independent calculations

Run `python -m portfolio.verify` from the project root. The calculation uses the aligned growth series and a sample standard deviation. No market-data request, training run or QuantStats dependency is needed for this check.

| Quantity | DDPG | NIFTY 50 | Equal weight |
|---|---:|---:|---:|
| Total return (%) | −14.370907 | 12.728284 | 0.822319 |
| Annual volatility (%) | 24.604936 | 12.978511 | 12.312930 |
| Annualized Sharpe | −0.204007 | 0.543638 | 0.095929 |
| Maximum drawdown (%) | −34.275987 | −15.766678 | −16.135503 |

The DDPG trough occurred on 24 February 2026. QuantStats labels the final underwater period as ending on 27 February. That date is the observation cutoff. The portfolio had not recovered its December 2024 peak. The QuantStats printout also contains different date-matching labels in its parameter headers. The three-way results here use an explicit common index constructed before the report call.

## Provenance

| Original artifact | SHA-256 |
|---|---|
| Colab results archive, ten members | `11b166d740eca851c8747ad37891199bca109ea77870cdbb78b0f4d587fd6183` |
| Executed notebook, archived as `notebooks/Executed.ipynb` | `36dc9da8e7695cb548735921989407efbc9442f87719b558cd4e9fe72a3d9325` |

The CSV checks establish consistency across the supplied files. They do not independently certify Yahoo Finance's historical prices or reproduce training from scratch. The first test row is available at displayed precision. Later stock-level closes, the fitted scaler and a complete reward trajectory are absent from the archive, so per-stock attribution and an exact replay require additional data.
