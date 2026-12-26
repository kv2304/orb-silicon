"""OMat24 validation structures, sorted into classes of material."""

import zlib

import lmdb
import numpy as np
import orjson
from ase import Atoms
from ase.data import chemical_symbols

GROUP_14 = {"C", "Ge", "Sn"}
IONIC = {"O", "F", "Cl", "Br", "I"}
CATIONS = {"Zn", "Cd", "Hg", "B", "Al", "Ga", "In"}
ANIONS = {"N", "P", "As", "Sb", "S", "Se", "Te"}
NONMETALS = {"H", "He", "B", "Ne", "Ar", "Kr", "Xe", "Rn", "At"} | ANIONS

CLASSES = ("silicon", "group 14", "semiconductor", "ionic", "metal")


def material_class(elements):
    """Return the class of a material, or None if it fits none of them."""
    elements = set(elements)
    if "Si" in elements:
        return "silicon"
    if elements & GROUP_14:
        return "group 14"
    if elements & IONIC:
        return "ionic"
    if elements <= CATIONS | ANIONS and elements & CATIONS and elements & ANIONS:
        return "semiconductor"
    if not elements & NONMETALS:
        return "metal"
    return None


def rows(path):
    """Yield the key and contents of every structure in an OMat24 file."""
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env, env.begin() as transaction:
        for key, value in transaction.cursor():
            if key.isdigit():
                yield int(key), orjson.loads(zlib.decompress(value))


def sample(path, count=60, seed=0):
    """Return the class of each chosen structure, one per composition."""
    found = {name: {} for name in CLASSES}
    for key, row in sorted(rows(path), key=lambda item: item[0]):
        name = material_class(chemical_symbols[Z] for Z in row["numbers"])
        if name:
            found[name].setdefault(row["data"]["composition_reduced"], key)
    rng = np.random.default_rng(seed)
    return {int(key): name for name in CLASSES
            for key in sorted(rng.choice(list(found[name].values()), count, replace=False))}


def load(path, chosen):
    """Return the chosen structures with their DFT energy and forces."""
    structures = {}
    for key, row in rows(path):
        if key in chosen:
            atoms = Atoms(row["numbers"], row["positions"], cell=row["cell"], pbc=row["pbc"])
            atoms.info.update(id=key, material_class=chosen[key], dft_energy=row["energy"])
            atoms.arrays["dft_force"] = np.array(row["forces"])
            structures[key] = atoms
    return [structures[key] for key in chosen]
