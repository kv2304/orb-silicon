"""Fixed test set, and whether the error breakdown depends on the seed."""

import csv
from pathlib import Path

import numpy as np
from ase.db import connect

from mlips.data import blocks, load, split
from mlips.evaluate import rms

ROOT = Path(__file__).resolve().parent.parent

structures = load(ROOT / "data" / "raw" / "gap18.xyz")
structures = [atoms for atoms in structures if atoms.info["config_type"] != "isolated_atom"]
types = np.array([atoms.info["config_type"] for atoms in structures])
numbers = blocks(structures)
test = split(structures)

with open(ROOT / "data" / "split.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["structure", "type", "block", "split"])
    for i, (name, number, held_out) in enumerate(zip(types, numbers, test)):
        writer.writerow([i, name, number, "test" if held_out else "train"])
print(f"train {np.sum(~test)}, test {np.sum(test)}")

with connect(ROOT / "data" / "raw" / "orb.db") as db:
    dF = [row.data["forces"] - atoms.arrays["dft_force"]
          for row, atoms in zip(db.select(), structures, strict=True)]

seeds = [split(structures, seed) for seed in range(20)]
print(f"{'type':20s} test  seed 0  20 seeds")
for name in [*np.unique(types), "all"]:
    members = (types == name) | (name == "all")
    error = [rms(np.concatenate([dF[i] for i in np.flatnonzero(members & t)]))
             for t in seeds if np.any(members & t)]
    if error:
        print(f"{name:20s} {np.sum(members & test):4d}  {error[0]:.3f}   "
              f"{np.mean(error):.3f} ± {np.std(error):.3f}")
