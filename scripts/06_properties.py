"""Phonons and vacancy energy of silicon before and after fine-tuning, against DFT."""

import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import torch
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.properties import dispersion, equation_of_state, phonons, vacancy

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DFT = "https://raw.githubusercontent.com/libAtoms/silicon-testing-framework/master/test-results"

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=["orb_0", "orb_50", "orb_100", "orb_200", "no_vacancy_400", "orb_400"])
args = parser.parse_args()


def dft(test):
    """Return the published DFT results of a test."""
    path = RAW / f"dft_{test}.json"
    if not path.exists():
        urlretrieve(f"{DFT}/model-CASTEP_ASE-test-{test}-properties.json", path)
    return json.loads(path.read_text())


reference = dft("phonon_diamond")
bands = {"DFT": np.array(reference["phonon_diamond_band_frequencies"])}
distances = np.array(reference["phonon_diamond_band_distances"])
rows = [{"model": "DFT", "lattice_constant_A": round(reference["a0"], 3), "bulk_modulus_GPa": 88.6,
         "optical_THz": round(bands["DFT"][0, 0, -1], 2), "phonon_rmse_THz": 0,
         "vacancy_eV": round(dft("vacancy-energy")["vacancy_energy"], 2), "converged": True}]

for checkpoint in args.models:
    kind, size = checkpoint.rsplit("_", 1)
    model, adapter = orb_v3_conservative_inf_omat(device="cpu", precision="float64", compile=False)
    if size != "0":
        model.load_state_dict(torch.load(ROOT / "ckpts" / f"{checkpoint}.pt", map_location="cpu"))
    calc = ORBCalculator(model, adapter, device="cpu")
    name = "Orb" if size == "0" else f"Orb + {size}" + (" no vacancies" if kind == "no_vacancy" else "")
    a, B = equation_of_state(calc)
    bands[name] = dispersion(phonons(calc, a))
    energy, converged = vacancy(calc, a)
    rows.append({"model": name, "lattice_constant_A": round(a, 3), "bulk_modulus_GPa": round(B, 1),
                 "optical_THz": round(bands[name][0, 0, -1], 2),
                 "phonon_rmse_THz": round(np.sqrt(np.mean((bands[name] - bands["DFT"]) ** 2)), 3),
                 "vacancy_eV": round(energy, 2), "converged": converged})
    print(rows[-1], flush=True)

with open(ROOT / "results" / "properties.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, rows[0])
    writer.writeheader()
    writer.writerows(rows)

last = list(bands)[-1]
styles = {"DFT": ("black", "-"), "Orb": ("tab:orange", "--"), last: ("tab:blue", "-")}
fig, ax = plt.subplots(figsize=(6, 4))
for name, (colour, line) in styles.items():
    for x, y in zip(distances, bands[name]):
        ax.plot(x, y, color=colour, ls=line, lw=1)
    ax.plot([], [], color=colour, ls=line, label=name)
edges = [distances[0, 0], *distances[:, -1]]
ax.set_xticks(edges, ["Γ", "X", "Γ", "L"])
for edge in edges:
    ax.axvline(edge, color="grey", lw=0.5)
ax.set(xlim=(edges[0], edges[-1]), ylim=(0, None), ylabel="Frequency (THz)")
ax.legend()
fig.savefig(ROOT / "figures" / "phonons.png", dpi=200, bbox_inches="tight")
