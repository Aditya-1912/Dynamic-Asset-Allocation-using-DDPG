# Verification record

[Research report](REPORT.md) · [Independent verifier](../portfolio/verify.py) · [Checksums](../SHA256SUMS) · [Export](../results/weekly_allocation_results.zip)

## Execution and provenance

The [clean notebook](../notebooks/Dynamic_Asset_Allocation_v2_DDPG_SAC_PPO.ipynb) embeds four CSVs from the [three-model fixed-action export](../archive/fixed-action/ddpg_sac_ppo_results.zip). The prior DDPG-only run is preserved separately in the [archive](../archive/README.md).

The [executed copy](../notebooks/Executed.ipynb) ran from the first through the nineteenth code cell in a fresh CPU kernel. The comparison used 27 fits of 50,000 steps. All 16 CSVs, all three charts, the settings and study notes from the repeat execution matched the original weekly export byte for byte. The checked-in ZIP preserves the original weekly checkpoints. Serialized archive hashes need not repeat across fresh training runs.

The recorded output of Cell 02 includes a legacy Gym maintenance notice from the environment. The weekly simulator itself uses Gymnasium. The last cell displays a file link on the original runtime. Use the [repository copy](../results/weekly_allocation_results.zip) to retrieve those results from GitHub.

## What the offline checks establish

Run `python -m portfolio.verify` and `python -m unittest discover -s tests -v` after installing [requirements.txt](../requirements.txt).

| Check | Evidence |
|---|---|
| Repository integrity | The root manifest identifies the notebooks, reports, chart assets, exported evidence and earlier experiment files. |
| Notebook correspondence | Each source cell matches its executed counterpart. All 19 code cells ran in order without error outputs. |
| Export integrity | The weekly ZIP contains 48 files plus its manifest. The 21 non-model files match the expanded copies. |
| Checkpoint metadata | Each of 27 archives contains a policy, the expected seed and the 50,000-step count. ZIP integrity and JSON metadata are checked without executing weights. |
| Date alignment | Each order uses the previous available signal date. The verifier reconstructs the weekly calendar and checks continuity through each terminal date. |
| Target constraints | All targets are nonnegative and sum to one. Learned targets obey the 30% cap at execution. |
| Independent accounting | The verifier reconstructs units, pre-trade drift, transaction volume, fees and daily equity from the five price columns and order targets. |
| Performance | The recomputed combined paths and seed metrics agree with saved results. Index growth matches the archived reference. All three cost assumptions are checked. |

### Why 5,978 records?

Each window contains nine individual seed accounts, three combined policy accounts and two same-stock references. Fourteen accounts times 427 intervals gives 5,978 ledger records across 42 stock portfolio paths. A record can have zero traded volume. The gross index has no simulated order ledger.

### Reading the result

| Historical metric | DDPG | SAC | PPO | Weekly equal | Buy and hold | Index |
|---|---:|---:|---:|---:|---:|---:|
| Return (%) | −1.4165 | 3.4455 | 6.9206 | 2.1666 | 0.7215 | 12.7283 |
| Maximum drawdown (%) | −17.8501 | −16.3369 | −15.2671 | −16.0954 | −16.1355 | −15.7667 |

These checks establish internal consistency of archived inputs and recorded outputs. They cannot independently validate every historical quote or certify the ability to trade at adjusted closing prices. The comparison period was already known during research. [Read the limitations](REPORT.md#6-external-validity-and-future-tests).
