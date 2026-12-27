"""Checks the phonons and vacancy energy with the Tersoff potential for silicon."""

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.tersoff import Tersoff, TersoffParameters

from mlips.properties import cost, dispersion, phonons, vacancy

LATTICE = 5.43209


@pytest.fixture
def calc():
    return Tersoff({("Si", "Si", "Si"): TersoffParameters(
        A=1830.8, B=471.18, lambda1=2.4799, lambda2=1.7322, lambda3=0, beta=1.1e-6, gamma=1,
        m=3, n=0.78734, c=1.0039e5, d=16.217, h=-0.59825, R=2.85, D=0.15)})


def test_phonons_match_published_tersoff_values(calc):
    bands = dispersion(phonons(calc, LATTICE))
    assert np.allclose(bands[0, 0], [0, 0, 0, 16.0736, 16.0736, 16.0736], atol=1e-3)
    assert np.allclose(bands[0, -1], [6.8927, 6.8927, 12.1956, 12.1956, 14.8987, 14.8987], atol=1e-3)


def test_phonons_ignore_residual_forces(calc):
    class Offset(Tersoff):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            half = len(self.results["forces"]) // 2
            self.results["forces"] = self.results["forces"] + np.repeat([[0.004], [-0.004]], half, axis=0)

    bands = dispersion(phonons(Offset(calc.parameters), LATTICE))
    assert np.allclose(bands, dispersion(phonons(calc, LATTICE)), atol=1e-3)


def test_vacancy_energy_matches_tersoff(calc):
    energy, converged = vacancy(calc, LATTICE)
    assert converged
    assert energy == pytest.approx(3.706, abs=0.005)


def test_cost_is_positive(calc):
    assert cost(calc, bulk("Si", "diamond", a=LATTICE), steps=2) > 0
