"""GAP-18 silicon DFT data (Bartók et al. 2018)."""

import numpy as np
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


def blocks(structures, length=10):
    """Return a block number for each structure, keeping neighbouring simulation frames together."""
    names = [str(atoms.info.get("castep_file_name", i)).split("/eval.castep")[0]
             for i, atoms in enumerate(structures)]
    kinds = [(atoms.info["config_type"], len(atoms)) for atoms in structures]
    numbers = np.empty(len(structures), dtype=int)
    start = 0
    for kind in dict.fromkeys(kinds):
        members = [i for i, k in enumerate(kinds) if k == kind]
        first = {}
        for i in members:
            first.setdefault(names[i], i)
        members.sort(key=lambda i: (first[names[i]], i))
        size = min(length, int(np.ceil(len(members) / 5)))
        numbers[members] = start + np.arange(len(members)) // size
        start = numbers[members].max() + 1
    return numbers


def split(structures, seed=0, fraction=0.2):
    """Return True for test structures, holding out whole blocks of every type and cell size."""
    rng = np.random.default_rng(seed)
    kinds = np.array([f"{atoms.info['config_type']} {len(atoms)}" for atoms in structures])
    numbers = blocks(structures)
    test = np.zeros(len(structures), dtype=bool)
    for kind in dict.fromkeys(kinds):
        choices = np.unique(numbers[kinds == kind])
        if len(choices) > 1:
            count = max(1, round(fraction * len(choices)))
            test |= np.isin(numbers, rng.choice(choices, count, replace=False))
    return test
