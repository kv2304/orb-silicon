# Data

The raw files go in `data/raw/` and are not in the repo.

| File | Source | Licence |
|---|---|---|
| `raw/gap18.xyz` | GAP-18 silicon training data, Bartók et al., Phys. Rev. X 8, 041048 (2018), from [silicon-testing-framework](https://github.com/libAtoms/silicon-testing-framework) (`models/GAP/gp_iter6_sparse9k.xml.xyz`), [10.5281/zenodo.1250555](https://doi.org/10.5281/zenodo.1250555) | "Other (open)" on Zenodo, no licence file in the repo |
| `raw/omat/data.aselmdb` | [OMat24](https://huggingface.co/datasets/facebook/OMAT24) validation set `rattled-300-subsampled` (20 December 2024 version), Barroso-Luque et al., [arXiv:2410.12771](https://arxiv.org/abs/2410.12771) | CC BY 4.0 |
| `split.csv` | Train and test structures, from `scripts/00_split.py` | |
| `omat_sample.csv` | 60 OMat24 structures from each of five classes, from `scripts/04_forgetting.py` | |

## Known issues

- GAP-18 uses the PW91 functional, so only energies relative to diamond silicon are compared.
- The 50 `surface_111_pandey` structures are labelled PBE. Orb's errors on them are in line with the other surfaces (force RMSE 0.120 eV/Å, against 0.117 for `surface_111`), so they are kept. Without them the pretrained test error is 0.079 instead of 0.080 eV/Å.
