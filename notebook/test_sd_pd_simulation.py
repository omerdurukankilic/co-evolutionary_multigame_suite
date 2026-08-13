import numpy as np
from sd_pd_simulation import SD_PD_Simulation


def make_3x3_all_sd_simulation():
    sim = SD_PD_Simulation(width=3, length=3, alpha=1.0, beta=4 / 9,
                            perspective_mode=1, strategy_mode=1, seed=1)
    agent_matrix = []
    for i in range(9):
        agent_matrix.append([i, "SD", "D", -1, 0, 0, 0])
    agent_matrix = np.reshape(np.array(agent_matrix), (3, 3, 7), order="F")
    init = [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]
    for r in range(3):
        for c in range(3):
            agent_matrix[r, c, 2] = init[r][c]
    sim.agent_matrix = agent_matrix
    return sim, init


def test_total_touches_and_derived_constants():
    sim = SD_PD_Simulation(width=3, length=3, alpha=1.0, beta=4 / 9,
                            perspective_mode=1, strategy_mode=1, seed=1)
    assert sim.total_touches == 16  # 2 * len(neighbors), neighbors defaults to Moore-8
    assert sim.min_payoff == 0
    assert sim.max_payoff == 48  # 2 * len(neighbors) * SD_payoff_matrix.max()
    assert sim.e_payoff_sd == 1.5  # mean(SD_TRPS) == mean([3, 2, 0, 1])


def test_3x3_all_sd_first_iteration_flips_initial_C_agents_to_D():
    sim, init = make_3x3_all_sd_simulation()
    sim.iteration()
    for r in range(3):
        for c in range(3):
            assert sim.agent_matrix[r, c, 2] == "D", (
                f"agent({r},{c}) started as {init[r][c]!r}, expected D after fix, "
                f"got {sim.agent_matrix[r, c, 2]!r}"
            )


def test_3x3_all_sd_field4_reaches_16_touches_per_agent():
    sim, _ = make_3x3_all_sd_simulation()
    sim.payoff_reset()
    for i in range(sim.width):
        for j in range(sim.length):
            sim.single_agent_iteration(i, j)
    for r in range(3):
        for c in range(3):
            # agent_matrix is a mixed-type numpy array, so numeric fields come
            # back as numpy.str_ (e.g. '16.0'), which never compares equal to
            # a Python int via `==` -- cast through float first.
            assert int(float(sim.agent_matrix[r, c, 4])) == 16
