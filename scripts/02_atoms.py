"""Atomic force error at silicon surfaces."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.db import connect

from mlips.data import load
from mlips.evaluate import rms
from mlips.plot import error_map
from mlips.structure import depth, neighbours

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

models = {"orb": "Orb v3", "mace_mh_1": "MACE-MH-1"}

structures = load(ROOT / "data" / "raw" / "gap18.xyz")
structures = [atoms for atoms in structures if atoms.info["config_type"] != "isolated_atom"]
types = np.array([atoms.info["config_type"] for atoms in structures])
surfaces = np.flatnonzero(np.char.startswith(types, "surface"))
vacancies = np.flatnonzero(types == "vacancy")

z = np.concatenate([depth(structures[i]) for i in surfaces])
edges = np.arange(0, 6)
layer = np.digitize(z, edges) - 1
bulk = np.concatenate([neighbours(structures[i]) for i in vacancies]) == 4

errors = {}
fig, ax = plt.subplots(figsize=(6, 4))
for name, label in models.items():
    with connect(ROOT / "data" / "raw" / f"{name}.db") as db:
        predictions = [row.data["forces"] for row in db.select()]
    dF = [F - atoms.arrays["dft_force"] for F, atoms in zip(predictions, structures, strict=True)]
    errors[name] = dF
    dF_surface = np.concatenate([dF[i] for i in surfaces])
    dF_bulk = np.concatenate([dF[i] for i in vacancies])[bulk]

    error = [rms(dF_surface[layer == k]) for k in range(len(edges))]
    line, = ax.plot(edges + 0.5, error, "o-", label=label)
    ax.axhline(rms(dF_bulk), color=line.get_color(), linestyle="--")
    print(f"{name:12s}", *(f"{x:.3f}" for x in error), f"bulk {rms(dF_bulk):.3f}")

ax.set_xlabel("depth below surface / Å")
ax.set_ylabel("force RMSE / eV Å$^{-1}$")
ax.set_ylim(bottom=0)
ax.legend(title="dashed: bulk atoms")

fig.savefig(FIG_DIR / "F_err-vs-depth.png", dpi=200, bbox_inches="tight")

slabs = np.flatnonzero(types == "surface_001")
order = np.argsort([rms(errors["orb"][i]) for i in slabs])
median = slabs[order[len(slabs) // 2]]
error_map(structures[median], {label: errors[name][median] for name, label in models.items()}).savefig(
    FIG_DIR / "F_err-map.png", dpi=200, bbox_inches="tight")
