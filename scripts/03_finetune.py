"""Fine-tune Orb on 50, 100, 200 and 400 structures and score each on the fixed test set."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from ase.db import connect
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.data import load, split
from mlips.evaluate import errors, predict
from mlips.finetune import VACANCIES, energy_shift, finetune, training_order

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400])
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--no-vacancies", action="store_true", help="leave vacancies out of training and validation")
parser.add_argument("--quick", action="store_true", help="small structures only, results not kept")
args = parser.parse_args()
RESULTS, CKPTS = ROOT / "results" / "finetune", ROOT / "ckpts"
if args.quick:
    RESULTS = CKPTS = ROOT / "ckpts" / "quick"
RESULTS.mkdir(parents=True, exist_ok=True)
CKPTS.mkdir(exist_ok=True)
PREFIX = "no_vacancy" if args.no_vacancies else "orb"


def save(rows, path):
    """Write rows to a csv file."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows({k: float(f"{x:.4g}") if isinstance(x, float) else x
                          for k, x in row.items()} for row in rows)


structures = load(ROOT / "data" / "raw" / "gap18.xyz")
structures = [atoms for atoms in structures if atoms.info["config_type"] != "isolated_atom"]
types = np.array([atoms.info["config_type"] for atoms in structures])
with open(ROOT / "data" / "split.csv") as file:
    test = np.array([row["split"] == "test" for row in csv.DictReader(file)])
assert np.array_equal(test, split(structures))

pretrained = []
with connect(ROOT / "data" / "raw" / "orb.db") as db:
    for atoms, row in zip(structures, db.select(), strict=True):
        prediction = atoms.copy()
        prediction.info["energy"] = row.data["energy"]
        prediction.arrays["forces"] = row.data["forces"]
        pretrained.append(prediction)

small = np.array([len(atoms) <= 64 for atoms in structures])
usable = small if args.quick else np.ones(len(structures), dtype=bool)
rest = np.flatnonzero(~test & usable)
inner = split([structures[i] for i in rest], seed=1)
train, validation = rest[~inner], rest[inner]
train = train[training_order(types[train])]
validation = validation[training_order(types[validation])]
if args.no_vacancies:
    train, validation = (part[~np.isin(types[part], VACANCIES)] for part in (train, validation))
validation = validation[:50]
test = np.flatnonzero(test & usable)
if args.quick:
    test = test[training_order(types[test])][:20]
shift = energy_shift([structures[i] for i in train], [pretrained[i].info["energy"] for i in train])

before = errors([structures[i] for i in test], [pretrained[i] for i in test])
save(before, RESULTS / "orb_0.csv")
print(f"pretrained: test force RMSE {next(r for r in before if r['type'] == 'all')['force_rmse_eV_A']:.4f}")

for size in args.sizes:
    if (RESULTS / f"{PREFIX}_{size}.csv").exists() and not args.quick:
        print(f"{size}: already done")
        continue
    print(f"{size} structures", flush=True)
    model, adapter = orb_v3_conservative_inf_omat(
        device="cpu", precision="float32-high", compile=False, train=True)
    log = finetune(model, adapter, [structures[i] for i in train[:size]],
                   [structures[i] for i in validation], shift, args.steps)
    torch.save(model.state_dict(), CKPTS / f"{PREFIX}_{size}.pt")
    save(log, RESULTS / f"{PREFIX}_log_{size}.csv" if args.no_vacancies else RESULTS / f"log_{size}.csv")

    predictions = predict([structures[i] for i in test], ORBCalculator(model, adapter, device="cpu"))
    after = errors([structures[i] for i in test], predictions)
    for name in ("all", "dia"):
        row = next(r for r in after if r["type"] == name)
        print(f"{size}: {name} force RMSE {row['force_rmse_eV_A']:.4f}", flush=True)
    save(after, RESULTS / f"{PREFIX}_{size}.csv")
