import numpy as np
import pytest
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


def test_agent_matrix_init_is_deterministic_for_a_given_seed():
    sim_a = SD_PD_Simulation(width=4, length=4, alpha=0.5, beta=0.5, seed=42)
    sim_a.agent_matrix_init()

    sim_b = SD_PD_Simulation(width=4, length=4, alpha=0.5, beta=0.5, seed=42)
    sim_b.agent_matrix_init()

    assert np.array_equal(sim_a.agent_matrix, sim_b.agent_matrix)


def test_agent_matrix_init_differs_for_different_seeds():
    sim_a = SD_PD_Simulation(width=4, length=4, alpha=0.5, beta=0.5, seed=1)
    sim_a.agent_matrix_init()

    sim_b = SD_PD_Simulation(width=4, length=4, alpha=0.5, beta=0.5, seed=2)
    sim_b.agent_matrix_init()

    assert not np.array_equal(sim_a.agent_matrix, sim_b.agent_matrix)


def test_agent_matrix_init_selects_exact_counts_from_alpha_beta():
    sim = SD_PD_Simulation(width=10, length=10, alpha=0.5, beta=0.5, seed=7)
    sim.agent_matrix_init()
    sd_count = sum(1 for r in range(10) for c in range(10) if sim.agent_matrix[r, c, 1] == "SD")
    c_count = sum(1 for r in range(10) for c in range(10) if sim.agent_matrix[r, c, 2] == "C")
    assert sd_count == 50
    assert c_count == 50


def test_agent_matrix_init_matches_independently_verified_10x10_grid():
    # Verified by direct execution before this plan was written (see the
    # plan's header) -- not hand-derived.
    sim = SD_PD_Simulation(width=10, length=10, alpha=0.5, beta=0.5, seed=7)
    sim.agent_matrix_init()

    expected_perspective = [
        ["PD", "PD", "SD", "SD", "PD", "PD", "PD", "SD", "PD", "SD"],
        ["SD", "PD", "SD", "PD", "SD", "PD", "SD", "SD", "PD", "SD"],
        ["SD", "SD", "PD", "PD", "PD", "PD", "SD", "SD", "SD", "PD"],
        ["SD", "PD", "SD", "PD", "PD", "SD", "PD", "PD", "SD", "PD"],
        ["SD", "SD", "SD", "SD", "PD", "SD", "PD", "PD", "PD", "PD"],
        ["SD", "PD", "PD", "PD", "SD", "PD", "PD", "PD", "SD", "SD"],
        ["SD", "PD", "SD", "SD", "PD", "PD", "PD", "SD", "SD", "SD"],
        ["SD", "SD", "PD", "SD", "SD", "PD", "PD", "PD", "PD", "PD"],
        ["SD", "SD", "PD", "SD", "PD", "SD", "PD", "SD", "PD", "PD"],
        ["SD", "PD", "PD", "SD", "SD", "PD", "SD", "SD", "SD", "SD"],
    ]
    expected_strategy = [
        ["D", "D", "D", "C", "C", "D", "C", "D", "C", "C"],
        ["C", "C", "C", "D", "D", "D", "D", "D", "D", "C"],
        ["C", "D", "C", "C", "D", "C", "D", "C", "D", "C"],
        ["D", "C", "C", "C", "C", "C", "D", "C", "C", "D"],
        ["C", "D", "D", "D", "D", "D", "D", "C", "D", "D"],
        ["C", "C", "C", "D", "C", "D", "C", "C", "D", "D"],
        ["C", "C", "C", "C", "C", "D", "C", "C", "C", "D"],
        ["D", "D", "C", "C", "C", "C", "C", "D", "D", "C"],
        ["D", "D", "D", "C", "D", "C", "D", "C", "D", "D"],
        ["D", "C", "D", "D", "D", "C", "D", "D", "C", "D"],
    ]
    actual_perspective = [[str(sim.agent_matrix[r, c, 1]) for c in range(10)] for r in range(10)]
    actual_strategy = [[str(sim.agent_matrix[r, c, 2]) for c in range(10)] for r in range(10)]
    assert actual_perspective == expected_perspective
    assert actual_strategy == expected_strategy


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


from rng import keyed_draw_float


def make_mixed_perspective_simulation(seed):
    # alpha=0.5-ish mix on a grid small enough to hand-check, large enough
    # (5x5) to avoid Moore-8 neighbor aliasing (see spec Section 5.1).
    sim = SD_PD_Simulation(width=5, length=5, alpha=0.5, beta=0.5,
                            perspective_mode=1, strategy_mode=1, seed=seed)
    sim.agent_matrix_init()
    return sim


def test_single_game_dp_draw_uses_keyed_rng_not_random_module():
    sim = make_mixed_perspective_simulation(seed=123)
    # Force a perspective mismatch between (0,0) and its neighbor (0,1).
    sim.agent_matrix[0, 0, 1] = "PD"
    sim.agent_matrix[0, 1, 1] = "SD"
    expected = keyed_draw_float(sim.seed, sim._iteration_count, 0, 0, 0, 1, 0)
    payoff_a, payoff_n, is_sd = sim.single_game(0, 0, 0, 1)
    chosen_pd = payoff_a == 1 and payoff_n == 1 and is_sd == 0
    assert chosen_pd == (expected < sim.dp)


def test_fermi_weight_uses_total_touches_scaled_min_max_payoff():
    # Regression test for bug #2 specifically (the min_payoff/max_payoff
    # fix in __init__) -- Task 4's own acceptance test (the all-SD 3x3
    # case) never exercises this, because it never has two neighbors with
    # differing perspectives, so it can't distinguish a correct
    # total_touches-scaled max_payoff (48) from a reverted, buggy
    # len(neighbors)-scaled one (24). This test pins the exact Fermi
    # adoption weight W for a known payoff gap, computed independently
    # (not derived from the code under test): with the fixed max_payoff=48,
    # a payoff gap of 24-22=2 (the D-agent vs C-agent field6 values from
    # the already-verified 3x3 case) gives W=0.39731466202150834. If
    # max_payoff regressed to the buggy 24, W would come out ~0.30294
    # instead -- a difference this test would catch.
    sim = SD_PD_Simulation(width=3, length=3, perspective_mode=1, seed=1)
    assert sim.max_payoff == 48
    diff = 24 - 22
    norm_diff = (diff - sim.min_payoff) / (sim.max_payoff - sim.min_payoff)
    W = 1 / (1 + np.exp(norm_diff / sim.K))
    assert abs(W - 0.39731466202150834) < 1e-9


def test_two_runs_with_same_seed_produce_identical_output():
    # agent_matrix_init() is now itself seed-determined (spec
    # 2026-08-15-keyed-population-generation.md), so a single seed
    # controls population AND iteration dynamics end to end -- no shared
    # starting grid workaround needed anymore.
    results = []
    for _ in range(2):
        sim = make_mixed_perspective_simulation(seed=42)
        sim.iteration()
        results.append(sim.agent_matrix.copy())
    assert np.array_equal(results[0], results[1])


def test_two_runs_with_different_seeds_produce_different_output():
    sim_a = make_mixed_perspective_simulation(seed=1)
    sim_a.iteration()

    sim_b = make_mixed_perspective_simulation(seed=2)
    sim_b.iteration()

    assert not np.array_equal(sim_a.agent_matrix, sim_b.agent_matrix)


def test_perspective_update_does_not_transpose_grid():
    # Regression test for a third bug found while wiring Phase C's parity
    # harness: perspective_update() used to build its per-cell results in
    # row-major order but reshape them with order="F", which silently
    # transposed the committed grid on any width==length board. This
    # reuses tests/parity/`s von_neumann4_5x5_fermi_conservative_seed2
    # fixture -- an asymmetric strategy grid, so
    # agent_perspective_update(i,j) is not guaranteed to equal
    # agent_perspective_update(j,i) -- and pins the correct (non-transposed)
    # expected perspective grid, independently re-derived by tracing
    # agent_perspective_update(i,j) for each cell directly (not just
    # re-running the buggy code and recording whatever it produced).
    width, length = 5, 5
    neighbors = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    sim = SD_PD_Simulation(width=width, length=length, neighbors=neighbors,
                            perspective_mode=1, strategy_mode=1, seed=2)
    agent_matrix = []
    for i in range(width * length):
        agent_matrix.append([i, "SD", "D", -1, 0, 0, 0])
    agent_matrix = np.reshape(np.array(agent_matrix), (width, length, 7), order="F")
    initial_perspective = [["PD" if (r + c) % 2 == 0 else "SD" for c in range(5)] for r in range(5)]
    initial_strategy = [["C" if (r * 5 + c) % 3 == 0 else "D" for c in range(5)] for r in range(5)]
    for r in range(width):
        for c in range(length):
            agent_matrix[r, c, 1] = initial_perspective[r][c]
            agent_matrix[r, c, 2] = initial_strategy[r][c]
    sim.agent_matrix = agent_matrix

    sim.iteration()

    expected_perspective = [
        ["SD", "SD", "SD", "SD", "PD"],
        ["SD", "SD", "SD", "PD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "PD", "SD", "SD"],
    ]
    actual_perspective = [[str(sim.agent_matrix[r, c, 1]) for c in range(length)] for r in range(width)]
    assert actual_perspective == expected_perspective


def test_agent_matrix_init_rejects_alpha_out_of_range():
    sim = SD_PD_Simulation(width=4, length=4, alpha=-0.1, beta=0.5, seed=1)
    with pytest.raises(ValueError):
        sim.agent_matrix_init()


def test_agent_matrix_init_rejects_beta_out_of_range():
    sim = SD_PD_Simulation(width=4, length=4, alpha=0.5, beta=1.5, seed=1)
    with pytest.raises(ValueError):
        sim.agent_matrix_init()


def test_population_stats_on_hand_set_3x3_grid():
    sim = SD_PD_Simulation(width=3, length=3, perspective_mode=1, strategy_mode=1, seed=1)
    sim.agent_matrix = np.array([
        [[0, "SD", "C", -1, 0, 50.0, 0], [1, "SD", "C", -1, 0, 50.0, 0], [2, "SD", "D", -1, 0, 50.0, 0]],
        [[3, "PD", "C", -1, 0, 50.0, 0], [4, "PD", "C", -1, 0, 50.0, 0], [5, "PD", "D", -1, 0, 50.0, 0]],
        [[6, "PD", "C", -1, 0, 50.0, 0], [7, "PD", "C", -1, 0, 50.0, 0], [8, "PD", "D", -1, 0, 50.0, 0]],
    ], dtype=object)
    sd_pct, c_pct, last_played_c_pct = sim.population_stats()
    assert sd_pct == pytest.approx(100.0 * 3 / 9)
    assert c_pct == pytest.approx(100.0 * 6 / 9)
    assert last_played_c_pct == 50.0


def test_perspective_grid_and_strategy_grid_read_back_agent_matrix():
    sim = SD_PD_Simulation(width=2, length=2, perspective_mode=1, strategy_mode=1, seed=1)
    sim.agent_matrix = np.array([
        [[0, "SD", "C", -1, 0, 0, 0], [1, "PD", "D", -1, 0, 0, 0]],
        [[2, "PD", "C", -1, 0, 0, 0], [3, "SD", "D", -1, 0, 0, 0]],
    ], dtype=object)
    assert sim.perspective_grid() == [["SD", "PD"], ["PD", "SD"]]
    assert sim.strategy_grid() == [["C", "D"], ["C", "D"]]


@pytest.mark.parametrize("mode_name", ["perspective_mode", "strategy_mode"])
@pytest.mark.parametrize("value", [-1, 2, 7])
def test_unknown_mode_is_rejected(mode_name, value):
    with pytest.raises(ValueError, match=mode_name):
        SD_PD_Simulation(width=3, length=3, **{mode_name: value})
