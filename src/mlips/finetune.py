"""Fine-tune Orb on DFT energies and forces, one structure at a time to fit in memory."""

import time

import numpy as np
import torch
from orb_models.common.training.util import get_optim

from mlips.evaluate import rms

WEIGHTS = {"energy": 1.0, "grad_forces": 1.0, "confidence": 0.0}
VACANCIES = ("vacancy", "divacancy")


def training_order(types, seed=0):
    """Return an order that visits every type in turn, so that any first part covers them evenly."""
    rng = np.random.default_rng(seed)
    turns = np.empty(len(types))
    for name in np.unique(types):
        members = rng.permutation(np.flatnonzero(types == name))
        turns[members] = np.arange(len(members))
    return np.lexsort((rng.random(len(types)), turns))


def energy_shift(structures, energies):
    """Return the energy per atom that puts DFT on the model's scale, matched at diamond silicon."""
    dia = [i for i, atoms in enumerate(structures) if atoms.info["config_type"] == "dia"]
    i = min(dia, key=lambda i: structures[i].info["dft_energy"] / len(structures[i]))
    return (energies[i] - structures[i].info["dft_energy"]) / len(structures[i])


def graph(atoms, adapter, shift):
    """Return a structure as a graph with its DFT energy and forces as targets."""
    copy = atoms.copy()
    energy = atoms.info["dft_energy"] + shift * len(atoms)
    copy.info = {
        "graph_targets": {"energy": torch.tensor([energy], dtype=torch.float32)},
        "node_targets": {"forces": torch.tensor(atoms.arrays["dft_force"], dtype=torch.float32)},
    }
    return adapter.from_ase_atoms_list([copy], device="cpu", output_dtype=torch.float32)


def force_rmse(model, graphs):
    """Return the force error over all atoms in eV/Å."""
    model.eval()
    dF = [(model.predict(g)[model.grad_forces_name] - g.node_targets["forces"]).detach().numpy()
          for g in graphs]
    model.train()
    return rms(np.concatenate(dF))


def finetune(model, adapter, train, validation, shift, steps, batch=4, peak_lr=1e-5, checks=10, seed=0):
    """Train on random batches, leave the model at its best validation error and return the log."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.disable_stress()
    model.loss_weights = WEIGHTS
    optimizer, scheduler = get_optim(peak_lr / 10, steps, model)  # warms up to ten times this
    held_out = [graph(atoms, adapter, shift) for atoms in validation]

    queue = []
    start = time.time()
    best = force_rmse(model, held_out)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    log = [{"step": 0, "loss": np.nan, "validation_rmse_eV_A": best, "minutes": 0.0}]
    losses = []
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        for _ in range(batch):
            queue = queue or list(rng.permutation(len(train)))
            terms = model.loss(graph(train[queue.pop()], adapter, shift)).log
            loss = terms["energy_loss"] + terms["grad_forces_loss"]  # the confidence term can be NaN
            (loss / batch).backward()
            losses.append(loss.item())
        assert np.isfinite(losses[-batch:]).all(), "loss is not finite"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()
        if step % max(1, steps // checks) == 0:
            error = force_rmse(model, held_out)
            if error < best:
                best = error
                state = {k: v.clone() for k, v in model.state_dict().items()}
            log.append({"step": step, "loss": np.mean(losses), "validation_rmse_eV_A": error,
                        "minutes": (time.time() - start) / 60})
            print(*(f"{k} {v:.4g}" for k, v in log[-1].items()), flush=True)
            losses = []
    model.load_state_dict(state)
    model.eval()
    return log
