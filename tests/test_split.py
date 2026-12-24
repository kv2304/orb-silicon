import numpy as np
from ase import Atoms

from mlips.data import blocks, split


def frames(name, count, files=None):
    return [Atoms("Si2", info={"config_type": name, **({"castep_file_name": files[i]} if files else {})})
            for i in range(count)]


structures = [
    *frames("dia", 100),
    *frames("crack", 7),
    *frames("amorph", 40, [f"aSi_{i % 20}/eval.castep{'.0' * (i // 20)}" for i in range(40)]),
    *frames("single", 1),
]
types = np.array([atoms.info["config_type"] for atoms in structures])


def test_blocks_stay_together():
    numbers, test = blocks(structures), split(structures)
    assert not set(numbers[test]) & set(numbers[~test])


def test_repeat_calculations_share_a_block():
    numbers = blocks(structures)[types == "amorph"]
    assert np.array_equal(numbers[:20], numbers[20:])


def test_every_type_is_trained_on_and_tested():
    test = split(structures)
    for name in ("dia", "crack", "amorph"):
        assert 0 < test[types == name].mean() < 0.5
    assert not test[types == "single"].any()


def test_same_seed_gives_same_split():
    assert np.array_equal(split(structures), split(structures))
