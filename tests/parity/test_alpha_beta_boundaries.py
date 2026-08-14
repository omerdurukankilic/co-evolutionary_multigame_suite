# tests/parity/test_alpha_beta_boundaries.py
"""agent_matrix_init()'s cell-placement loop uses Python's global `random`
module directly (not SD_PD_Simulation's `seed` constructor argument, which
only feeds the per-iteration keyed RNG -- see notebook/sd_pd_simulation.py's
agent_matrix_init(), which never reads self.seed). So each trial below
explicitly reseeds the global `random` module itself, via random.seed(trial),
to get real, reproducible, independent random orderings across trials --
passing seed=trial to the constructor alone would not vary anything here.
"""
import random

import pytest

from sd_pd_simulation import SD_PD_Simulation


@pytest.fixture(autouse=True)
def _restore_random_state():
    # agent_matrix_init() draws from Python's global `random` module
    # directly (see module docstring above), so every test in this file
    # calls random.seed(...) -- that must not leak into whatever runs
    # after it in the same pytest session.
    saved_state = random.getstate()
    yield
    random.setstate(saved_state)


def _all_perspectives_and_strategies(sim):
    perspectives = {str(sim.agent_matrix[r, c, 1]) for r in range(sim.width) for c in range(sim.length)}
    strategies = {str(sim.agent_matrix[r, c, 2]) for r in range(sim.width) for c in range(sim.length)}
    return perspectives, strategies


def test_alpha_1_converts_every_cell_to_sd():
    for trial in range(5):
        random.seed(trial)
        sim = SD_PD_Simulation(width=4, length=4, alpha=1.0, beta=0.0)
        sim.agent_matrix_init()
        perspectives, _ = _all_perspectives_and_strategies(sim)
        assert perspectives == {"SD"}, f"trial {trial}: expected all SD, got {perspectives}"


def test_alpha_0_converts_no_cell_all_stay_pd():
    for trial in range(5):
        random.seed(trial)
        sim = SD_PD_Simulation(width=4, length=4, alpha=0.0, beta=0.0)
        sim.agent_matrix_init()
        perspectives, _ = _all_perspectives_and_strategies(sim)
        assert perspectives == {"PD"}, f"trial {trial}: expected all PD, got {perspectives}"


def test_beta_1_converts_every_cell_to_c():
    for trial in range(5):
        random.seed(trial)
        sim = SD_PD_Simulation(width=4, length=4, alpha=0.0, beta=1.0)
        sim.agent_matrix_init()
        _, strategies = _all_perspectives_and_strategies(sim)
        assert strategies == {"C"}, f"trial {trial}: expected all C, got {strategies}"


def test_beta_0_converts_no_cell_all_stay_d():
    for trial in range(5):
        random.seed(trial)
        sim = SD_PD_Simulation(width=4, length=4, alpha=0.0, beta=0.0)
        sim.agent_matrix_init()
        _, strategies = _all_perspectives_and_strategies(sim)
        assert strategies == {"D"}, f"trial {trial}: expected all D, got {strategies}"
