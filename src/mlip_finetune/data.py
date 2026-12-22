"""GAP-18 silicon DFT data (Bartók et al. 2018)."""

from ase.io import read


def load(path):
    """Read every GAP-18 structure with its DFT labels under lowercase names."""
    structures = read(path, index=":", format="extxyz")
    for atoms in structures:
        for labels in (atoms.info, atoms.arrays):
            for name in [name for name in labels if name.startswith("DFT_")]:
                labels[name.lower()] = labels.pop(name)
    return structures
