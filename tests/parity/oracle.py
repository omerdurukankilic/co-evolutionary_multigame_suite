"""Runs a fixture's `input` block against Phase A's notebook/sd_pd_simulation.py
(the oracle every golden fixture in this suite is generated from and checked
against) and returns the `expected`-shaped result.

The sys.path setup below duplicates conftest.py's, deliberately: conftest.py
only runs under pytest's collection, but this module is also meant to be
importable from a bare `uv run python generate_golden.py` (see that file's
docstring) with no pytest involved -- it needs to be able to find
notebook/'s oracle modules on its own either way.
"""
import sys
from pathlib import Path

_NOTEBOOK_DIR = Path(__file__).resolve().parent.parent.parent / "notebook"
if str(_NOTEBOOK_DIR) not in sys.path:
    sys.path.insert(0, str(_NOTEBOOK_DIR))

import numpy as np

from sd_pd_simulation import SD_PD_Simulation


def run_case(input_spec: dict) -> dict:
    width = input_spec["width"]
    length = input_spec["length"]
    sim = SD_PD_Simulation(
        width=width,
        length=length,
        neighbors=input_spec["neighbors"],
        perspective_mode=input_spec["perspective_mode"],
        strategy_mode=input_spec["strategy_mode"],
        seed=input_spec["seed"],
    )

    agent_matrix = []
    for i in range(width * length):
        agent_matrix.append([i, "SD", "D", -1, 0, 0, 0])
    agent_matrix = np.reshape(np.array(agent_matrix), (width, length, 7), order="F")

    for r in range(width):
        for c in range(length):
            agent_matrix[r, c, 1] = input_spec["initial_perspective"][r][c]
            agent_matrix[r, c, 2] = input_spec["initial_strategy"][r][c]
    sim.agent_matrix = agent_matrix

    sim.iteration()

    return {
        "grid": [[str(sim.agent_matrix[r, c, 2]) for c in range(length)] for r in range(width)],
        "perspective": [[str(sim.agent_matrix[r, c, 1]) for c in range(length)] for r in range(width)],
        "field4": [[float(sim.agent_matrix[r, c, 4]) for c in range(length)] for r in range(width)],
        "field3_after_avg": [[float(sim.agent_matrix[r, c, 3]) if float(sim.agent_matrix[r, c, 4]) > 0 else None
                                for c in range(length)] for r in range(width)],
    }
