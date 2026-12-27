"""Seconds per atom for one energy and force call, by model and cell size."""

import csv
import platform
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from mace.calculators import mace_mp
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.data import load
from mlips.properties import cost

ROOT = Path(__file__).resolve().parent.parent

model, adapter = orb_v3_conservative_inf_omat(device="cpu", precision="float32-high", compile=False)
models = {"orb": ORBCalculator(model, adapter, device="cpu"),
          "mace_mh_1": mace_mp(model="mh-1", head="omat_pbe", device="cpu", default_dtype="float32")}

rows = []
for name, calc in models.items():
    for repeat in (2, 3, 4):
        atoms = bulk("Si", "diamond", a=5.461, cubic=True).repeat(repeat)
        rows.append({"model": name, "atoms": len(atoms), "ms_per_atom": round(1000 * cost(calc, atoms), 3),
                     "hardware": f"{platform.machine()} CPU, {torch.get_num_threads()} threads, float32"})
        print(rows[-1], flush=True)

structures = load(ROOT / "data" / "raw" / "gap18.xyz")
for kind, size in (("dia", 128), ("vacancy", 215)):
    times = [float(atoms.info["castep_run_time"]) for atoms in structures
             if atoms.info["config_type"] == kind and len(atoms) == size]
    rows.append({"model": f"dft {kind}", "atoms": size, "ms_per_atom": round(1000 * np.median(times) / size, 1),
                 "hardware": "CASTEP, cores not recorded"})
    print(rows[-1])

with open(ROOT / "results" / "cost.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, rows[0])
    writer.writeheader()
    writer.writerows(rows)
