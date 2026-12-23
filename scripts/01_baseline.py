"""Pretrained Orb and MACE against GAP-18 silicon DFT."""

import csv
import sys
from pathlib import Path

from ase.db import connect
from mace.calculators import mace_mp
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.data import load
from mlips.evaluate import errors, predict
from mlips.properties import equation_of_state

ROOT = Path(__file__).resolve().parent.parent


def orb(precision):
    """Return Orb v3 as a calculator."""
    precision = "float32-high" if precision == "float32" else precision
    model, adapter = orb_v3_conservative_inf_omat(device="cpu", precision=precision, compile=False)
    return ORBCalculator(model, adapter, device="cpu")


def mace_mh_1(precision):
    """Return MACE-MH-1 with its OMat24 head as a calculator."""
    return mace_mp(model="mh-1", head="omat_pbe", device="cpu", default_dtype=precision)


models = {"orb": orb, "mace_mh_1": mace_mh_1}

with open(ROOT / "results" / "diamond_silicon.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["model", "lattice_constant_A", "bulk_modulus_GPa"])
    writer.writerow(["dft", 5.461, 88.6])
    for name, model in models.items():
        a, B = equation_of_state(model("float64"))
        writer.writerow([name, round(a, 3), round(B, 1)])
        print(f"{name:20s} {a:.3f} {B:.1f}")

structures = load(ROOT / "data" / "raw" / "gap18.xyz")
structures = [atoms for atoms in structures if atoms.info["config_type"] != "isolated_atom"]

for name in sys.argv[1:] or models:
    predictions = predict(structures, models[name]("float32"))

    with connect(ROOT / "data" / "raw" / f"{name}.db", append=False) as db:
        for atoms in predictions:
            db.write(atoms, config_type=atoms.info["config_type"],
                     data={"energy": atoms.info["energy"], "forces": atoms.arrays["forces"]})

    rows = errors(structures, predictions)
    with open(ROOT / "results" / f"{name}_baseline.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(x), 4) if k.endswith(("_A", "_atom")) else x
                             for k, x in row.items()})
            print(f"{row['type']:20s} {row['force_rmse_eV_A']:.3f} {row['energy_rmse_meV_atom']:.1f}")
