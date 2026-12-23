"""Pretrained Orb against GAP-18 silicon DFT."""

import csv
from pathlib import Path

from ase.db import connect
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.data import load
from mlips.evaluate import errors, predict

ROOT = Path(__file__).resolve().parent.parent

structures = load(ROOT / "data" / "raw" / "gap18.xyz")
structures = [atoms for atoms in structures if atoms.info["config_type"] != "isolated_atom"]

model, adapter = orb_v3_conservative_inf_omat(device="cpu", compile=False)
predictions = predict(structures, ORBCalculator(model, adapter, device="cpu"))

with connect(ROOT / "data" / "raw" / "orb.db", append=False) as db:
    for atoms in predictions:
        db.write(atoms, config_type=atoms.info["config_type"],
                 data={"energy": atoms.info["energy"], "forces": atoms.arrays["forces"]})

rows = errors(structures, predictions)
with open(ROOT / "results" / "orb_baseline.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, rows[0])
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(float(x), 4) if k.endswith(("_A", "_atom")) else x
                         for k, x in row.items()})
        print(f"{row['type']:20s} {row['force_rmse_eV_A']:.3f} {row['energy_rmse_meV_atom']:.1f}")
