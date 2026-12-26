"""Checks that materials land in the right class."""

import pytest

from mlips.omat import material_class


@pytest.mark.parametrize("elements, name", [
    (["Si", "O"], "silicon"),
    (["Ge"], "group 14"),
    (["Ga", "As"], "semiconductor"),
    (["Zn", "O"], "ionic"),
    (["Na", "Cl"], "ionic"),
    (["Fe", "Ni"], "metal"),
    (["Fe", "S"], None),
])
def test_material_class(elements, name):
    assert material_class(elements) == name
