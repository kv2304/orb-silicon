"""Atomic force error on a held-out silicon surface before and after fine-tuning."""

import csv
from pathlib import Path

import numpy as np
import torch
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.pretrained import orb_v3_conservative_inf_omat

from mlips.data import load
from mlips.evaluate import predict, rms
from mlips.plot import error_map

ROOT = Path(__file__).resolve().parent.parent

structures = load(ROOT / "data" / "raw" / "gap18.xyz")
structures = [atoms for atoms in structures if atoms.info["config_type"] != "isolated_atom"]
with open(ROOT / "data" / "split.csv") as file:
    test = [row["split"] == "test" for row in csv.DictReader(file)]
slabs = [atoms for atoms, held_out in zip(structures, test, strict=True)
         if held_out and atoms.info["config_type"] == "surface_001"]

errors = {}
for label, checkpoint in {"Orb v3": None, "Fine-tuned on 400": "orb_400.pt"}.items():
    model, adapter = orb_v3_conservative_inf_omat(device="cpu", precision="float32-high", compile=False)
    if checkpoint:
        model.load_state_dict(torch.load(ROOT / "ckpts" / checkpoint, map_location="cpu"))
    predictions = predict(slabs, ORBCalculator(model, adapter, device="cpu"))
    errors[label] = [p.arrays["forces"] - atoms.arrays["dft_force"] for p, atoms in zip(predictions, slabs)]
    print(f"{label}: {rms(np.concatenate(errors[label])):.4f} eV/Å, each slab",
          *(f"{rms(dF):.3f}" for dF in errors[label]))

median = np.argsort([rms(dF) for dF in errors["Orb v3"]])[len(slabs) // 2]
fig = error_map(slabs[median], {label: dF[median] for label, dF in errors.items()})
fig.savefig(ROOT / "figures" / "F_err-map-finetuned.png", dpi=200, bbox_inches="tight")
