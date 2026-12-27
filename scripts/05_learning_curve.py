"""Force error against training set size, on silicon and on other materials."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mlips.omat import CLASSES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LABELS = {"all": "all silicon", "dia": "diamond-structure silicon"}


def read(path):
    """Return the rows of a csv file."""
    with open(path) as file:
        return list(csv.DictReader(file))


sizes = sorted(int(path.stem.split("_")[1]) for path in (RESULTS / "finetune").glob("orb_*.csv"))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

tables = [{row["type"]: float(row["force_rmse_eV_A"]) for row in read(RESULTS / "finetune" / f"orb_{size}.csv")}
          for size in sizes]
for name, label in LABELS.items():
    left.plot(sizes, [table[name] for table in tables], "o-", label=label)
left.set(xlabel="training structures", ylabel="force RMSE / eV Å$^{-1}$", title="silicon")
left.set_ylim(bottom=0)
left.legend()

rows = read(RESULTS / "forgetting.csv")
error = {(int(row["trained_on"]), int(row["id"])): float(row["force_mae_eV_A"]) for row in rows}
tested = sorted({int(row["trained_on"]) for row in rows})
for shift, name in enumerate(CLASSES):
    ids = sorted({int(row["id"]) for row in rows if row["class"] == name})
    before = np.array([error[0, i] for i in ids])
    changes = [100 * (np.array([error[size, i] for i in ids]) - before) / before.mean() for size in tested]
    mean = [change.mean() for change in changes]
    spread = [change.std(ddof=1) / np.sqrt(len(ids)) for change in changes]
    right.errorbar(np.array(tested) + 4 * (shift - 2), mean, spread, fmt="o-", capsize=2, label=name)
    print(f"{name:14s}", *(f"{size}: {m:+.1f} ± {s:.1f}%" for size, m, s in zip(tested, mean, spread)))
right.axhline(0, color="k", linestyle="--", linewidth=1)
right.set(xlabel="silicon training structures", ylabel="change in force error / %", title="other materials (OMat24)")
right.legend()

fig.savefig(ROOT / "figures" / "learning_curve.png", dpi=200)
