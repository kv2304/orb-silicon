# orb-silicon

Fine-tunes the Orb v3 interatomic potential on silicon DFT calculations, then tests whether it can predict a vacancy it never saw. Benchmarks forces, phonons, and vacancy energy against DFT.

<p align="center">
  <img src="figures/F_err-map-finetuned.png" alt="Force error on each atom of a silicon surface before and after fine-tuning" width="850">
</p>

Force error on each atom of a silicon surface kept out of training, in cross-section. Fine-tuned on 400 structures, 36 with vacancies.

## Run

Needs Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
jupyter notebook notebooks/01_finetune.ipynb
```

Uses the saved results, no retraining needed.

## Accuracy and speed

RMSEs are against DFT, with forces and energies on 466 test structures.

| | Orb v3 | 400, no vacancies | 50, 3 vacancies | 400, 36 vacancies | DFT |
|---|---|---|---|---|---|
| Force RMSE (eV/Å) | 0.080 | 0.064 | 0.065 | 0.062 | |
| Energy RMSE (meV/atom) | 32.8 | 5.3 | 7.9 | 5.3 | |
| Phonon RMSE (THz) | 0.128 | 0.064 | 0.067 | 0.065 | |
| Vacancy force RMSE (eV/Å) | 0.064 | 0.048 | 0.040 | 0.037 | |
| Vacancy energy (eV) | 3.08 | 3.36 | 3.55 | 3.56 | 3.67 |

Columns are training set sizes, plus 50 structures for validation. One run each.

| | Atoms | Time per atom per step |
|---|---|---|
| Orb v3 | 216 | 2.8 ms |
| MACE-MH-1 | 216 | 5.8 ms |
| DFT | 128 | 5.8 s |

Orb and MACE on an M2 CPU; DFT run times from dataset, computed on multiple facilities. Fine-tuning takes 1 to 1.5 hours.

## Equations

```math
E_v = E_{N-1} - \frac{N-1}{N} E_N \qquad (1)
```

```math
\omega^2 \mathbf{e} = D(\mathbf{q})\, \mathbf{e} \qquad (2)
```

(1) is the vacancy energy, $N = 216$. (2) gives the phonon frequencies from the dynamical matrix $D$.

Models are [Orb v3](https://arxiv.org/abs/2504.06231) and [MACE-MH-1](https://arxiv.org/abs/2510.25380). Data from [Bartók et al.](https://doi.org/10.1103/PhysRevX.8.041048) and [OMat24](https://arxiv.org/abs/2410.12771), see `data/README.md`.
