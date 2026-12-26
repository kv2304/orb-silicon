import numpy as np

from mlips.finetune import training_order


def test_training_sets_cover_every_type_and_grow():
    types = np.array(["dia"] * 50 + ["crack"] * 5 + ["liq"] * 20)
    order = training_order(types)
    assert sorted(order) == list(range(len(types)))
    assert set(types[order[:3]]) == {"dia", "crack", "liq"}
    assert list(types[order[:15]]).count("crack") == 5
