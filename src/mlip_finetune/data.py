"""GAP-18 silicon DFT data (Bartók et al. 2018)."""

from ase.calculators.singlepoint import SinglePointCalculator
from ase.db import connect
from ase.io import read


def load(path):
    """Read every GAP-18 structure with its DFT labels under lowercase names."""
    structures = read(path, index=":", format="extxyz")
    for atoms in structures:
        for labels in (atoms.info, atoms.arrays):
            for name in [name for name in labels if name.startswith("DFT_")]:
                labels[name.lower()] = labels.pop(name)
    return structures


def save(structures, path):
    """Write structures to a new ASE database with their DFT energy and forces."""
    with connect(path, append=False) as db:
        for atoms in structures:
            atoms.calc = SinglePointCalculator(
                atoms, energy=atoms.info["dft_energy"], forces=atoms.arrays["dft_force"]
            )
            db.write(atoms, config_type=atoms.info["config_type"])
