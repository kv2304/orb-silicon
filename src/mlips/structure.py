"""Where atoms sit in a structure."""

import numpy as np
from ase.neighborlist import neighbor_list


def height(atoms):
    """Return the height of each atom above the bottom face of a slab in Å."""
    spacing = 1 / np.linalg.norm(np.linalg.inv(atoms.cell).T, axis=1)
    s = atoms.get_scaled_positions()
    ordered = np.sort(s, axis=0)
    gaps = np.diff(ordered, axis=0, append=ordered[:1] + 1)
    axis = np.argmax(gaps.max(axis=0) * spacing)
    vacuum = np.argmax(gaps[:, axis])
    bottom = ordered[(vacuum + 1) % len(atoms), axis]
    z = (s[:, axis] - bottom) % 1
    z[np.isclose(z, 1)] = 0
    return z * spacing[axis]


def depth(atoms):
    """Return the distance of each atom below the nearest face of a slab in Å."""
    z = height(atoms)
    return np.minimum(z, z.max() - z)


def neighbours(atoms, cutoff=2.85):
    """Return the number of neighbours of each atom within the cutoff in Å."""
    return np.bincount(neighbor_list("i", atoms, cutoff), minlength=len(atoms))
