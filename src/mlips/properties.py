"""Bulk properties of silicon from an interatomic potential."""

import time

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.eos import EquationOfState
from ase.optimize import BFGS
from ase.units import GPa
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

PATH = [[0, 0, 0], [0, 0.5, 0.5], [1, 1, 1], [0.5, 0.5, 0.5]]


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


def phonons(calc, a, repeat=4, displacement=0.03):
    """Return the finite-displacement phonons of diamond silicon."""
    primitive = bulk("Si", "diamond", a=a)
    phonon = Phonopy(PhonopyAtoms(symbols=["Si", "Si"], cell=primitive.cell[:], positions=primitive.positions),
                     supercell_matrix=repeat * np.eye(3, dtype=int), log_level=0)
    phonon.generate_displacements(distance=displacement)
    forces = []
    for cell in [phonon.supercell, *phonon.supercells_with_displacements]:
        atoms = Atoms(cell.symbols, cell=cell.cell, positions=cell.positions, pbc=True)
        atoms.calc = calc
        forces.append(atoms.get_forces())
    phonon.forces = np.array(forces[1:]) - forces[0]
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()
    return phonon


def dispersion(phonon, points=PATH, n=50):
    """Return the frequencies in THz along straight lines between the points."""
    return np.array([phonon.run_qpoints(np.linspace(start, end, n)).frequencies
                     for start, end in zip(points, points[1:])])


def vacancy(calc, a, repeat=3, fmax=0.01, steps=300):
    """Return the relaxed vacancy formation energy in eV and whether the relaxation converged."""
    crystal = bulk("Si", "diamond", a=a, cubic=True).repeat(repeat)
    crystal.calc = calc
    E_atom = crystal.get_potential_energy() / len(crystal)
    atoms = crystal.copy()
    to_vacancy = -atoms.get_distances(0, range(len(atoms)), mic=True, vector=True)
    neighbours = np.argsort(np.linalg.norm(to_vacancy, axis=1))[1:5]
    atoms.positions[neighbours] += np.array([0.13, 0.14, 0.15, 0.16])[:, None] * to_vacancy[neighbours]
    del atoms[0]
    atoms.rattle(0.1, seed=42)
    atoms.calc = calc
    converged = BFGS(atoms, logfile=None).run(fmax=fmax, steps=steps)
    return atoms.get_potential_energy() - len(atoms) * E_atom, bool(converged)


def cost(calc, atoms, steps=10):
    """Return the median seconds per atom for one energy and force call."""
    atoms = atoms.copy()
    times = []
    for step in range(steps + 2):
        atoms.rattle(0.01, seed=step)
        start = time.perf_counter()
        calc.calculate(atoms, ["energy", "forces"])
        times.append(time.perf_counter() - start)
    return np.median(times[2:]) / len(atoms)
