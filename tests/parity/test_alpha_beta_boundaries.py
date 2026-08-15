# tests/parity/test_alpha_beta_boundaries.py
"""agent_matrix_init()'s cell-placement now routes through the same keyed
RNG as the rest of the simulation (spec
2026-08-15-keyed-population-generation.md), so `seed` passed to the
constructor genuinely and deterministically controls the population --
no external random.seed() workaround needed anymore (that workaround is
what this file used to require; see git history before this change if
you need the old version for reference).
"""
from sd_pd_simulation import SD_PD_Simulation


def _all_perspectives_and_strategies(sim):
    perspectives = {str(sim.agent_matrix[r, c, 1]) for r in range(sim.width) for c in range(sim.length)}
    strategies = {str(sim.agent_matrix[r, c, 2]) for r in range(sim.width) for c in range(sim.length)}
    return perspectives, strategies


def test_alpha_1_converts_every_cell_to_sd():
    for trial in range(5):
        sim = SD_PD_Simulation(width=4, length=4, alpha=1.0, beta=0.0, seed=trial)
        sim.agent_matrix_init()
        perspectives, _ = _all_perspectives_and_strategies(sim)
        assert perspectives == {"SD"}, f"trial {trial}: expected all SD, got {perspectives}"


def test_alpha_0_converts_no_cell_all_stay_pd():
    for trial in range(5):
        sim = SD_PD_Simulation(width=4, length=4, alpha=0.0, beta=0.0, seed=trial)
        sim.agent_matrix_init()
        perspectives, _ = _all_perspectives_and_strategies(sim)
        assert perspectives == {"PD"}, f"trial {trial}: expected all PD, got {perspectives}"


def test_beta_1_converts_every_cell_to_c():
    for trial in range(5):
        sim = SD_PD_Simulation(width=4, length=4, alpha=0.0, beta=1.0, seed=trial)
        sim.agent_matrix_init()
        _, strategies = _all_perspectives_and_strategies(sim)
        assert strategies == {"C"}, f"trial {trial}: expected all C, got {strategies}"


def test_beta_0_converts_no_cell_all_stay_d():
    for trial in range(5):
        sim = SD_PD_Simulation(width=4, length=4, alpha=0.0, beta=0.0, seed=trial)
        sim.agent_matrix_init()
        _, strategies = _all_perspectives_and_strategies(sim)
        assert strategies == {"D"}, f"trial {trial}: expected all D, got {strategies}"
