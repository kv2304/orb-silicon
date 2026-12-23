"""Bulk properties of silicon from an interatomic potential."""

import numpy as np
from ase.build import bulk
from ase.eos import EquationOfState
from ase.units import GPa


def equation_of_state(calc):
    """Return the lattice constant in Å and bulk modulus in GPa of diamond silicon."""
    V, E = [], []
    for a in np.linspace(5.3, 5.62, 9):
        atoms = bulk("Si", "diamond", a=a)
        atoms.calc = calc
        V.append(atoms.get_volume())
        E.append(atoms.get_potential_energy())
    V_0, _, B = EquationOfState(V, E, eos="birchmurnaghan").fit()
    return (4 * V_0) ** (1 / 3), B / GPa
