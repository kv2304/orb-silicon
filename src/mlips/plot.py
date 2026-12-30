"""Force error drawn on each atom of a slab."""

import matplotlib.pyplot as plt
import numpy as np

from mlips.structure import height


def error_map(slab, errors):
    """Return a figure of a slab seen from the side, one panel for each model's force errors."""
    x, y, _ = slab.get_positions(wrap=True).T
    front = np.argsort(-y)
    fig, axes = plt.subplots(1, len(errors), figsize=(9, 3.6), sharey=True)
    for (label, dF), ax in zip(errors.items(), axes):
        points = ax.scatter(x[front], height(slab)[front], c=np.linalg.norm(dF, axis=1)[front], s=170,
                            vmin=0, vmax=0.45, edgecolors="k", linewidths=0.5)
        ax.set_title(label)
        ax.set_xlabel("$x$ / Å")
        ax.set_aspect("equal")
    axes[0].set_ylabel("height / Å")
    fig.colorbar(points, ax=axes, label="force error / eV Å$^{-1}$", shrink=0.8, extend="max")
    return fig
