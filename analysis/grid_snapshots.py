"""Fig. 4 equivalent: a panel row of grid snapshots (PD-D/PD-C/SD-D/SD-C
encoding) for one (alpha, beta) config across its recorded steps. Ported
from the original study's mx_to_heatmap()/heatmap_arrange() for matching
visual style. See
docs/superpowers/specs/2026-08-15-results-plotting-design.md Section 5.
"""
import matplotlib

# Must be set before importing pyplot: see statmaps.py for why (headless
# environments have no display, and the default backend would error on
# fig.savefig()).
matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from io_utils import load_snapshot_json

# Matches the original study's mx_to_heatmap encoding exactly.
_CODE = {("PD", "D"): 2.0, ("PD", "C"): 4.0, ("SD", "D"): 6.0, ("SD", "C"): 8.0}
_CODE_TO_LABEL = {2.0: "PD-D", 4.0: "PD-C", 6.0: "SD-D", 8.0: "SD-C"}


def _encode(perspective_grid, strategy_grid):
    width = len(perspective_grid)
    length = len(perspective_grid[0])
    return [[_CODE[(perspective_grid[x][y], strategy_grid[x][y])] for y in range(length)]
            for x in range(width)]


def _encode_steps(steps):
    """Encode every step's grid up front so the legend can be computed from
    all of them before any panel is drawn."""
    return [np.array(_encode(s["perspective"], s["strategy"])) for s in steps]


def _legend_labels(encoded_grids):
    """Label set (and matching encoded values) for the legend, covering
    every category that appears in ANY panel -- not just the first.
    Perspective and strategy genuinely evolve across recorded steps, so a
    later panel can show a category (e.g. PD-C) that never appeared in step
    0; building the legend from step 0 alone would silently drop it even
    though it's rendered on the plot (colors/norm are fixed across panels).
    """
    all_values = np.unique(np.concatenate([g.ravel() for g in encoded_grids]))
    labels = [_CODE_TO_LABEL[v] for v in all_values]
    return labels, all_values


def plot_grid_snapshots(snapshot_json_path, output_path):
    data = load_snapshot_json(snapshot_json_path)
    steps = data["steps"]

    encoded_grids = _encode_steps(steps)
    labels, all_values = _legend_labels(encoded_grids)

    fig, axes = plt.subplots(1, len(steps), dpi=500)
    if len(steps) == 1:
        axes = [axes]

    for panel_index, (step_data, encoded) in enumerate(zip(steps, encoded_grids)):
        ax = axes[panel_index]
        ax.set_axis_off()
        im = ax.matshow(encoded, cmap="bwr", vmin=1, vmax=10)
        ax.set_title(f"Step: {step_data['step']}", y=-0.25)
        ax.title.set_size(7)

        if panel_index == 0:
            colors = [im.cmap(im.norm(v)) for v in all_values]
            patches = [mpatches.Patch(color=colors[i], label=labels[i])
                       for i in range(len(all_values))]
            plt.legend(handles=patches, bbox_to_anchor=(1.3, 0.5), loc=10, borderaxespad=0,
                       prop={"size": 6})

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
