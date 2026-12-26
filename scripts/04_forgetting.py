"""Error of each fine-tuned Orb on five classes of OMat24 material."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.evaluate import predict
from mlips.omat import CLASSES, load, sample

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "omat" / "data.aselmdb"
CHOSEN = ROOT / "data" / "omat_sample.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--sizes", type=int, nargs="+", default=[0, 50, 100, 200, 400])
parser.add_argument("--ckpts", type=Path, default=ROOT / "ckpts")
parser.add_argument("--out", type=Path, default=ROOT / "results" / "forgetting.csv")
args = parser.parse_args()

if not CHOSEN.exists():
    with open(CHOSEN, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "class"])
        writer.writerows(sample(RAW).items())
with open(CHOSEN) as file:
    chosen = {int(row["id"]): row["class"] for row in csv.DictReader(file)}
structures = load(RAW, chosen)
classes = np.array([atoms.info["material_class"] for atoms in structures])

table, force = [], {}
for size in args.sizes:
    weights = args.ckpts / f"orb_{size}.pt"
    if size and not weights.exists():
        print(f"{size}: not trained yet")
        continue
    model, adapter = orb_v3_conservative_inf_omat(device="cpu", precision="float32-high", compile=False)
    if size:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    predictions = predict(structures, ORBCalculator(model, adapter, device="cpu"))
    force[size] = np.array([np.abs(p.arrays["forces"] - s.arrays["dft_force"]).mean()
                            for p, s in zip(predictions, structures)])
    energy = np.array([1000 * abs(p.info["energy"] - s.info["dft_energy"]) / len(s)
                       for p, s in zip(predictions, structures)])
    table += [{"trained_on": size, "class": s.info["material_class"], "id": s.info["id"],
               "formula": s.get_chemical_formula(), "atoms": len(s),
               "force_mae_eV_A": f"{f:.4g}", "energy_error_meV_atom": f"{e:.4g}"}
              for s, f, e in zip(structures, force[size], energy)]
    for name in CLASSES:
        members = classes == name
        line = f"{size:4d} {name:14s} force {force[size][members].mean():.4f} energy {energy[members].mean():6.1f}"
        if size and 0 in force:
            change = (force[size] - force[0])[members]
            line += f" change {change.mean():+.4f} ± {change.std(ddof=1) / np.sqrt(len(change)):.4f}"
        print(line, flush=True)

args.out.parent.mkdir(exist_ok=True)
with open(args.out, "w", newline="") as file:
    writer = csv.DictWriter(file, table[0])
    writer.writeheader()
    writer.writerows(table)
