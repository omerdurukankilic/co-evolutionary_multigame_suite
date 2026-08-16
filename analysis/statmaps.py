"""Figs. 1-3 equivalent: population-level percentage heatmaps over the
(alpha, beta) sweep grid. Ported from the original study's
plot_statmap() for matching visual style. See
docs/superpowers/specs/2026-08-15-results-plotting-design.md Section 5.
"""
import matplotlib

# Must be set before importing pyplot, and before any other module in
# this process imports it: this module runs in headless/CI environments
# with no display, and the default interactive backend would error (or
# try to open a window) on fig.savefig(). Agg is the non-interactive
# raster backend and is all we need for writing PNGs to disk.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from io_utils import final_iteration_by_point, load_sweep_csv

_MODE_FIELD = {
    "cooperate-strategy": "c_strategy_pct",
    "last-played-cooperate": "last_played_c_pct",
    "snowdrift-perspective": "sd_perspective_pct",
}


def plot_statmap(sweep_csv_path, mode, output_path):
    if mode not in _MODE_FIELD:
        raise ValueError(f"mode must be one of {sorted(_MODE_FIELD)}, got {mode!r}")
    field = _MODE_FIELD[mode]

    rows = load_sweep_csv(sweep_csv_path)
    final_by_point = final_iteration_by_point(rows)

    alphas = sorted({a for a, _b in final_by_point})
    betas = sorted({b for _a, b in final_by_point})
    missing = [(a, b) for b in betas for a in alphas if (a, b) not in final_by_point]
    if missing:
        raise ValueError(
            f"sweep CSV does not cover a complete alpha x beta grid -- "
            f"missing {len(missing)} combination(s): {missing}"
        )
    grid = np.array([[final_by_point[(a, b)][field] / 100.0 for a in alphas] for b in betas])

    fig = plt.figure(figsize=(15, 8), dpi=500)
    ax = fig.add_subplot(111)
    pos = ax.imshow(grid, aspect="auto", interpolation="none", cmap="bwr", vmin=0, vmax=1)

    for (i, j), value in np.ndenumerate(grid):
        ax.text(j, i, "%.4f" % value, va="center", ha="center")

    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels(["%.2f" % a for a in alphas])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Alpha (Initial SD Perspective Ratio)")

    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels(["%.2f" % b for b in betas])
    ax.set_ylabel("Beta (Initial C Strategy Ratio)")

    fig.colorbar(pos, ax=ax)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
