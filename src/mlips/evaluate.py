"""Errors of an interatomic potential against DFT."""

import numpy as np


def predict(structures, calc):
    """Return copies of the structures with the calculator's energies and forces."""
    predictions = []
    for atoms in structures:
        prediction = atoms.copy()
        calc.calculate(prediction, ["energy", "forces"])
        prediction.info["energy"] = float(calc.results["energy"])
        prediction.arrays["forces"] = calc.results["forces"].astype(float)
        predictions.append(prediction)
    return predictions


def relative_energies(structures, label):
    """Return energies per atom relative to diamond silicon in meV."""
    E = np.array([atoms.info[label] / len(atoms) for atoms in structures])
    E_dft = [atoms.info["dft_energy"] / len(atoms) if atoms.info["config_type"] == "dia" else np.inf
             for atoms in structures]
    return 1000 * (E - E[np.argmin(E_dft)])


def rms(x):
    """Return the root mean square."""
    return np.sqrt(np.mean(np.square(x)))


def errors(structures, predictions):
    """Return the force and energy errors of each type of structure, worst first."""
    dE = relative_energies(predictions, "energy") - relative_energies(structures, "dft_energy")
    types = np.array([atoms.info["config_type"] for atoms in structures])
    rows = []
    for name in [*np.unique(types), "all"]:
        members = np.flatnonzero((types == name) | (name == "all"))
        F_dft = np.concatenate([structures[i].arrays["dft_force"] for i in members])
        F = np.concatenate([predictions[i].arrays["forces"] for i in members])
        rows.append({
            "type": str(name),
            "structures": len(members),
            "atoms": len(F),
            "dft_force_rms_eV_A": rms(F_dft),
            "force_rmse_eV_A": rms(F - F_dft),
            "force_mae_eV_A": np.abs(F - F_dft).mean(),
            "energy_rmse_meV_atom": rms(dE[members]),
        })
    return sorted(rows, key=lambda row: -row["force_rmse_eV_A"])
