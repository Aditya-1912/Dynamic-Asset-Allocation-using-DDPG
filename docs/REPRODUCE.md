# Reproduce the weekly experiment

[Project](../README.md) · [Clean notebook](../notebooks/Dynamic_Asset_Allocation_v2_DDPG_SAC_PPO.ipynb) · [Executed copy](../notebooks/Executed.ipynb) · [Audit](AUDIT.md)

## 1. Inspect or verify the recorded run

The saved evidence can be inspected without retraining. Download the [complete ZIP](../results/weekly_allocation_results.zip), or use the expanded tables in [results](../results/README.md).

From the repository root on Linux or macOS with Python 3.12, run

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

Visit [localhost:8501](http://localhost:8501). The **Performance** tab includes calendar subsets. The first and last years are partial. The **Weekly weights** view displays combined targets, and **Validation & costs** presents all three windows. **Study files** provides the notebook, reports and results archive.

## 2. Train in Google Colab

1. Download the [clean notebook](../notebooks/Dynamic_Asset_Allocation_v2_DDPG_SAC_PPO.ipynb) and upload it to [Google Colab](https://colab.research.google.com/). Choose a CPU runtime.
2. Leave `QUICK = False` in Cell 02 for the 27-fit comparison. Each fit collects 50,000 steps. To test the pipeline, set it to `True` for nine fits of 1,000 steps with one seed. The quick export has a different name and should be kept separate.
3. Select **Runtime → Run all**. Cell 01 may use the internet to install dependencies. Cell 03 verifies and reads the embedded CSV snapshot. It requires no additional market-data upload.
4. Inspect the calendar in Cell 05. Cell 08 checks the environment and the accounting assumptions. Cell 10 trains. After an interruption in the same live session, rerun Cell 10 to reuse completed, checked fits. Rerunning Cell 09 clears that in-memory record.
5. Review the performance, individual seeds and costs in Cells 13–15. Cell 19 writes and checks `weekly_allocation_results.zip`. If the browser blocks the automatic download, retrieve it in the Files panel. Use **File → Download → Download .ipynb** before the runtime disconnects to save the executed copy.

Use a fresh working directory so a run cannot replace an earlier output. Runtime and floating-point results depend on the CPU and library versions. A different result can be internally consistent. The version record is in [settings.json](../results/settings.json).

## 3. Optional local training

Use a separate virtual environment. The training dependencies are much larger than those needed to verify the archive. The archived run used a CPU build of PyTorch.

```bash
python3.12 -m venv .training
source .training/bin/activate
python -m pip install -r requirements-notebook.txt
python -m jupyter lab notebooks/Dynamic_Asset_Allocation_v2_DDPG_SAC_PPO.ipynb
```

Select the training kernel, run the cells in order and download the ZIP from the working directory. To check a new weekly ZIP with the analysis environment, run

```bash
python -m portfolio.verify --export /path/to/weekly_allocation_results.zip
```

Use this flag for exports with the current weekly schema, including the quick check. The older fixed-action ZIPs have different layouts. The default command also checks the repository evidence and expects the three-seed, 50,000-step settings.
