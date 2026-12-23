"""Validate the saved run offline, including the original notebook and export."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from .analysis import ROOT, RESULTS, read_study


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output(cell):
    return "\n".join("".join(item.get("text", item.get("data", {}).get("text/plain", [])))
                     for item in cell["outputs"])


def verify_saved_run(study):
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        checksum, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum,
                f"Checksum mismatch for {name}")

    def cells(filename):
        nb = json.loads((ROOT / "notebooks" / filename).read_bytes())
        return nb["cells"]

    clean = cells("Dynamic_Asset_Allocation_DDPG_5_Stocks.ipynb")
    executed = cells("Executed.ipynb")
    for a, b in zip(clean, executed, strict=True):
        require(a["cell_type"] == b["cell_type"] and "".join(a["source"]).strip()
                == "".join(b["source"]).strip(), "Notebook sources disagree")
        if a["cell_type"] == "code":
            require(a["execution_count"] is None and not a["outputs"], "Rerun copy has outputs")
            require(all(o["output_type"] != "error" for o in b["outputs"]), "Cell error")
    code = [c for c in executed if c["cell_type"] == "code"]
    require([c["execution_count"] for c in code] == list(range(1, 53)), "Execution order")
    require("4,063 common training sessions" in output(code[21]), "Training calendar")
    require(len(study.growth) == 487 and "487 matched closes" in output(code[46]), "Test calendar")
    raw = re.search(r"Raw action \[([^\]]+)\]", output(code[31]))
    require(raw is not None and np.allclose(np.fromstring(raw.group(1), sep=" "),
            study.allocation["Raw action"], rtol=1e-6, atol=1e-12), "Cell 32 differs")
    # Cell 45 displays prices to two decimal places, so allow for rounding.
    first = re.search(r"^2024-03-12\s+(.+)$", output(code[44]), re.MULTILINE)
    require(first is not None, "Missing first test close")
    values = np.fromstring(first.group(1), sep=" ") * study.allocation["Raw action"].to_numpy()
    require(np.allclose(100 * values / values.sum(), study.allocation["Starting value share (%)"],
                        rtol=0, atol=1e-5), "Starting capital differs from first prices")
    for name, row in study.performance.iterrows():
        lines = [line[len(name):] for line in output(code[47]).splitlines()
                 if line.startswith(name)]
        require(np.allclose(np.fromstring(" ".join(lines), sep=" "), row, atol=0.00051,
                            rtol=0), f"Cell 48 differs for {name}")
    charts = [item["data"]["image/png"] for item in code[49]["outputs"]
              if "image/png" in item.get("data", {})]
    require(len(charts) == 14, "Expected 14 QuantStats charts")
    for i, image in enumerate(charts, 1):
        require(base64.b64decode("".join(image)) ==
                (RESULTS / "quantstats" / f"{i:02d}.png").read_bytes(), f"Chart {i} differs")
    require((RESULTS / "quantstats" / "metrics.txt").read_text().strip()
            in output(code[49]), "QuantStats text differs")
    # Only read JSON. Never import, unpickle or execute weights from an archive.
    with ZipFile(RESULTS / "ddpg_five_stocks.zip") as checkpoint:
        data = json.loads(checkpoint.read("data"))
        require(checkpoint.testzip() is None and "policy.pth" in checkpoint.namelist(),
                "Damaged checkpoint")
        require(data["num_timesteps"] == study.config["timesteps"]
                and data["seed"] == study.config["seed"], "Checkpoint mismatch")
        require(data["policy_kwargs"]["net_arch"] == {"pi": [128, 128], "qf": [400, 300]},
                "Unexpected network dimensions")
    return len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Check tables in a new unzipped run")
    args = parser.parse_args()
    study = read_study(args.export or RESULTS)
    if args.export is None:
        print(f"Validated {verify_saved_run(study)} checksums, both notebooks and checkpoint metadata.")
    print(f"{len(study.growth)} aligned closes, {len(study.returns)} returns, 12 metrics matched.")
    print(study.performance.round(4).to_string())


if __name__ == "__main__":
    main()
