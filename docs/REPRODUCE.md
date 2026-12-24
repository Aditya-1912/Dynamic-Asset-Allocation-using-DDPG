# Reproduce the study

[Overview](../README.md) · [Verification scope](AUDIT.md) · [Model card](MODEL_CARD.md)

## 1. Inspect the recorded result

Open the [PDF](../reports/DDPG-Study.pdf) or the [executed notebook](../notebooks/Executed.ipynb). The notebook contains the complete Colab output. The [results index](../results/README.md) links to every CSV, the chart gallery and the model checkpoint.

The Python dashboard uses a small, separate dependency set. It reads the saved series directly. It never requests quotes or executes a serialized policy.

### Linux and macOS

From the directory containing `app.py`, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m portfolio.verify
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m portfolio.verify
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Visit [localhost:8501](http://localhost:8501). Expect **487 aligned closes, 486 returns and 12 matching metrics**. The full-period comparison should show a DDPG return of −14.37%. The dashboard's year selector rebases at the preceding year's final close when available. This retains the first return of each new year. A window's drawdown uses its own running peak.

## 2. Repeat training in Colab

1. Download [Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb](../notebooks/Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb) and upload it to [Google Colab](https://colab.research.google.com/).
2. Start a fresh CPU runtime with internet access. Choose **Runtime → Run all**. No Drive mount or API key is required.
3. Cell 02 contains the ticker order and split. Leave them unchanged for a comparable run. Cell 03 requests data, Cell 25 checks model inputs and Cell 30 trains for 5,000 steps.
4. Cell 31 saves and reloads the checkpoint. Cell 32 predicts once after reset. Cell 48 displays the three-series table, Cell 50 displays QuantStats and Cell 51 plots capital concentration.
5. After Cell 52, use the Files panel to download `ddpg_results.zip`. Use **File → Download → Download .ipynb** separately to preserve all 14 QuantStats figures and cell outputs. Download both before the runtime disconnects.

The environment logs at 1,000-step intervals and at episode boundaries. A reset in the step counter is expected. One episode spans 4,062 steps because the final row supplies the terminal observation. The Stable-Baselines3 counter confirms the overall 5,000 steps. The original notebook uses Gym's older interface through Shimmy, so a Gym maintenance notice may appear.

### If the ZIP is missing

For the recorded study, download the [original ten-file export](../results/ddpg_results.zip) directly from this repository. For a fresh run, use the steps below to recover your own output.

Check for the message `Saved 10 files in ddpg_results.zip`. If the runtime still has the files, rerun Cell 52. In a new Colab cell use

```python
from pathlib import Path
from google.colab import files

archive = Path("ddpg_results.zip").resolve()
print(archive, archive.exists())
if archive.is_file():
    files.download(str(archive))
```

A disconnected runtime can discard its local files. An executed notebook alone preserves displayed outputs but cannot recover the full checkpoint or unprinted daily series.

## 3. Optional local training

Use a separate virtual environment. Package installation and quote downloads require internet access. The training environment is heavier than the dashboard because it includes PyTorch.

```bash
python3.12 -m venv .training
source .training/bin/activate
python -m pip install -r requirements-notebook.txt
python -m jupyter lab notebooks/Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb
```

Select the kernel from the training environment and run the cells in order. The archive appears in the kernel's working directory. If a download fails, inspect the ticker, connection and any Yahoo rate limit before retrying the affected download. Run subsequent dependent cells again.

The package versions that produced the recorded output are in [run_config.json](../results/run_config.json). Cell 01 pins major RL components but permits version ranges for several other packages. PyTorch builds and revised adjusted prices can change a subsequent run despite a fixed seed. The reference run used Colab. Local Jupyter is an alternative setup and may differ.

## 4. Check a fresh export independently

Extract your own run to a separate directory and run the following from the project root with the dashboard environment active. The final argument is the folder directly containing `growth.csv`.

```bash
python -m portfolio.verify --export /path/to/extracted/ddpg_results
```

This checks the configured experiment, date alignment, action normalization and internal metric consistency. It allows a different realized result. The default command without `--export` additionally checks the archived notebooks, metadata, charts and hashes. Keep the original archived run intact so alternative models remain directly comparable.

## 5. Reproducibility limits

The saved CSVs support an offline recomputation of all headline metrics. Exact reconstruction from raw quotes requires the original adjusted data snapshot, fitted scaler, environment and random state. The export did not include all of these. Never load a checkpoint from an untrusted source. The verifier only reads the checkpoint's archive structure and JSON metadata.
