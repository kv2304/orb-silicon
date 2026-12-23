"""Atomic force error at silicon surfaces."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.db import connect

from mlips.data import load
from mlips.evaluate import rms
from mlips.structure import depth, height, neighbours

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
slab = structures[median]
x, y, _ = slab.get_positions(wrap=True).T
front = np.argsort(-y)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for (name, label), ax in zip(models.items(), axes):
    error = np.linalg.norm(errors[name][median], axis=1)
    points = ax.scatter(x[front], height(slab)[front], c=error[front], s=170,
                        vmin=0, vmax=0.45, edgecolors="k", linewidths=0.5)
    ax.set_title(label)
    ax.set_xlabel("$x$ / Å")
    ax.set_aspect("equal")
axes[0].set_ylabel("height / Å")
fig.colorbar(points, ax=axes, label="force error / eV Å$^{-1}$", shrink=0.8, extend="max")
fig.savefig(FIG_DIR / "F_err-map.png", dpi=200, bbox_inches="tight")
