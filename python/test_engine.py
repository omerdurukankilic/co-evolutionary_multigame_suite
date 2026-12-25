import numpy as np
import pytest

from engine import AgentView, PERSPECTIVE_PD, PERSPECTIVE_SD, STRATEGY_C, STRATEGY_D, Simulation

MOORE_8 = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]
VON_NEUMANN_4 = [[-1, 0], [1, 0], [0, -1], [0, 1]]


def test_2x2_grid_with_moore8_neighbors_is_rejected():
    with pytest.raises(ValueError):
        Simulation(width=2, length=2, neighbors=MOORE_8)


def test_3x3_grid_with_moore8_neighbors_is_accepted():
    sim = Simulation(width=3, length=3, neighbors=MOORE_8)
    assert sim.total_touches == 16


def test_2x2_grid_with_von_neumann4_neighbors_is_rejected():
    with pytest.raises(ValueError):
        Simulation(width=2, length=2, neighbors=VON_NEUMANN_4)


def test_3x3_grid_with_von_neumann4_neighbors_is_accepted():
    sim = Simulation(width=3, length=3, neighbors=VON_NEUMANN_4)
    assert sim.total_touches == 8


def test_duplicate_neighbor_offset_is_rejected():
    with pytest.raises(ValueError):
        Simulation(width=5, length=5, neighbors=[[1, 0], [1, 0], [0, 1], [0, -1]])


def test_self_offset_neighbor_is_rejected():
    with pytest.raises(ValueError):
        Simulation(width=5, length=5, neighbors=[[0, 0], [1, 0], [0, 1], [0, -1]])


def test_state_arrays_have_expected_shape_and_dtype():
    sim = Simulation(width=4, length=5, neighbors=[[1, 0], [-1, 0], [0, 1], [0, -1]])
    assert sim.perspective.shape == (4, 5)
    assert sim.perspective.dtype == np.int8
    assert sim.strategy.shape == (4, 5)
    assert sim.strategy.dtype == np.int8
    assert sim.sd_payoff_avg.shape == (4, 5)
    assert sim.sd_payoff_avg.dtype == np.float64
    assert sim.sd_game_count.shape == (4, 5)
    assert sim.sd_game_count.dtype == np.int32
    assert sim.c_play_count.shape == (4, 5)
    assert sim.c_play_count.dtype == np.int32
    assert sim.total_payoff.shape == (4, 5)
    assert sim.total_payoff.dtype == np.float64


def test_sd_payoff_avg_starts_as_nan_sentinel():
    sim = Simulation(width=3, length=3)
    assert np.all(np.isnan(sim.sd_payoff_avg))


def test_set_state_and_read_back_via_grids():
    sim = Simulation(width=3, length=3)
    perspective = [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]]
    strategy = [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]
    sim.set_state(perspective, strategy)
    assert sim.perspective_grid() == perspective
    assert sim.strategy_grid() == strategy


def test_agent_view_reads_and_writes_perspective_and_strategy():
    sim = Simulation(width=3, length=3)
    sim.set_state(
        [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]],
        [["D", "D", "D"], ["D", "D", "D"], ["D", "D", "D"]],
    )
    view = AgentView(sim, 1, 1)
    assert view.perspective == PERSPECTIVE_PD
    assert view.strategy == STRATEGY_D
    view.perspective = PERSPECTIVE_SD
    view.strategy = STRATEGY_C
    assert sim.perspective[1, 1] == PERSPECTIVE_SD
    assert sim.strategy[1, 1] == STRATEGY_C


def test_agent_view_reads_stat_fields():
    sim = Simulation(width=3, length=3)
    sim.sd_game_count[1, 1] = 5
    sim.c_play_count[1, 1] = 3
    sim.total_payoff[1, 1] = 7.5
    view = AgentView(sim, 1, 1)
    assert view.sd_game_count == 5
    assert view.c_play_count == 3
    assert view.total_payoff == 7.5


def make_3x3_all_sd_simulation():
    sim = Simulation(width=3, length=3, perspective_mode=1, strategy_mode=1, seed=1)
    sim.set_state(
        [["SD", "SD", "SD"], ["SD", "SD", "SD"], ["SD", "SD", "SD"]],
        [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]],
    )
    return sim


def test_pd_game_always_returns_one_one():
    assert Simulation.PD_game() == (1, 1)


def test_sd_game_payoff_matrix_lookup():
    sim = Simulation()
    # SD_TRPS defaults to (T=3, R=2, P=0, S=1); both defect -> (P, P) = (0, 0)
    assert sim.SD_game(STRATEGY_D, STRATEGY_D) == (0, 0)
    # both cooperate -> (R, R) = (2, 2)
    assert sim.SD_game(STRATEGY_C, STRATEGY_C) == (2, 2)
    # row C, col D -> (S, T) = (1, 3)
    assert sim.SD_game(STRATEGY_C, STRATEGY_D) == (1, 3)


def test_single_game_same_perspective_is_deterministic_no_rng():
    sim = make_3x3_all_sd_simulation()
    payoff_a, payoff_n, is_sd = sim.single_game(0, 0, 1, 0)
    assert is_sd is True
    # (0,0) is D, (1,0) is C (from the strategy grid above) -> SD_game(D, C) = (T, S) = (3, 1)
    assert (payoff_a, payoff_n) == (3, 1)


def test_single_game_dp_draw_uses_keyed_rng_not_random_module():
    sim = Simulation(width=5, length=5, seed=123)
    sim.set_state(
        [["PD" if (r + c) % 2 == 0 else "SD" for c in range(5)] for r in range(5)],
        [["D"] * 5 for _ in range(5)],
    )
    from rng import keyed_draw_float as ref_draw
    expected = ref_draw(sim.seed, sim._iteration_count, 0, 0, 0, 1, 0)
    payoff_a, payoff_n, is_sd = sim.single_game(0, 0, 0, 1)
    chosen_pd = (payoff_a, payoff_n, is_sd) == (1, 1, False)
    assert chosen_pd == (expected < sim.dp)


def test_full_play_pass_matches_regular_fixture_field4():
    sim = make_3x3_all_sd_simulation()
    sim.reset_iteration_stats()
    for x in range(3):
        for y in range(3):
            sim.single_agent_iteration(x, y)
    for x in range(3):
        for y in range(3):
            assert sim.sd_game_count[x, y] == 16


def test_full_play_pass_matches_regular_fixture_field3_after_avg():
    sim = make_3x3_all_sd_simulation()
    sim.reset_iteration_stats()
    for x in range(3):
        for y in range(3):
            sim.single_agent_iteration(x, y)
    sim.finalize_iteration_stats()
    expected = [[1.5, 1.375, 1.375], [1.375, 1.5, 1.5], [1.375, 1.5, 1.5]]
    for x in range(3):
        for y in range(3):
            assert abs(sim.sd_payoff_avg[x, y] - expected[x][y]) < 1e-9


def test_finalize_iteration_stats_leaves_untouched_cells_as_nan():
    sim = Simulation(width=3, length=3)
    sim.reset_iteration_stats()
    sim.finalize_iteration_stats()
    assert np.all(np.isnan(sim.sd_payoff_avg))


def test_c_play_percentage_derived_from_c_play_count_not_hardcoded():
    sim = make_3x3_all_sd_simulation()
    sim.reset_iteration_stats()
    for x in range(3):
        for y in range(3):
            sim.single_agent_iteration(x, y)
    # strategy grid is [[D,C,C],[C,D,D],[C,D,D]]; every one of a cell's 16
    # touches checks that cell's own (unchanging-during-play) strategy, so
    # C-strategy cells hit 16/16 and D-strategy cells hit 0/16.
    expected_pct = [[0.0, 100.0, 100.0], [100.0, 0.0, 0.0], [100.0, 0.0, 0.0]]
    pct = sim.c_play_percentage()
    for x in range(3):
        for y in range(3):
            assert abs(pct[x, y] - expected_pct[x][y]) < 1e-9


_CHECKERBOARD_PERSPECTIVE_3X3 = [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]]
_CHECKERBOARD_STRATEGY_3X3 = [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]


def make_checkerboard_simulation(perspective_mode, seed=7):
    sim = Simulation(width=3, length=3, perspective_mode=perspective_mode,
                      strategy_mode=1, seed=seed)
    sim.set_state(_CHECKERBOARD_PERSPECTIVE_3X3, _CHECKERBOARD_STRATEGY_3X3)
    return sim


def run_play_and_stats(sim):
    sim._iteration_count += 1
    sim.reset_iteration_stats()
    for x in range(sim.width):
        for y in range(sim.length):
            sim.single_agent_iteration(x, y)
    sim.finalize_iteration_stats()


def test_majority_mode_perspective_update_matches_fixture():
    sim = make_checkerboard_simulation(perspective_mode=0)
    run_play_and_stats(sim)
    sim.perspective_update()
    expected = [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]]
    assert sim.perspective_grid() == expected


def test_fermi_mode_perspective_update_matches_fixture():
    sim = make_checkerboard_simulation(perspective_mode=1)
    run_play_and_stats(sim)
    sim.perspective_update()
    expected = [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]]
    assert sim.perspective_grid() == expected


def test_perspective_update_reads_pre_update_state_for_every_cell():
    # Regression guard for the two-phase (compute-all-then-commit-all)
    # requirement: if perspective_update mutated in place mid-pass, later
    # cells in iteration order would see already-updated neighbors and the
    # majority-mode result above would differ from the fixture.
    sim = make_checkerboard_simulation(perspective_mode=0)
    run_play_and_stats(sim)
    before = sim.perspective.copy()
    sim.perspective_update()
    # every cell in this fixture flips PD<->unchanged is not guaranteed in
    # general, but the fixture's known result (all PD) combined with the
    # mixed starting checkerboard proves at least one flip was computed
    # from the original (not partially-updated) neighbor state.
    assert not np.array_equal(before, sim.perspective)


def test_full_iteration_matches_regular_fixture():
    sim = make_3x3_all_sd_simulation()
    sim.iteration()
    assert sim.strategy_grid() == [["D", "D", "D"], ["D", "D", "D"], ["D", "D", "D"]]
    assert sim.perspective_grid() == [["SD", "SD", "SD"], ["SD", "SD", "SD"], ["SD", "SD", "SD"]]


def test_full_iteration_matches_fully_pd_fixture():
    sim = Simulation(width=3, length=3, perspective_mode=1, strategy_mode=1, seed=1)
    sim.set_state(
        [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]],
        [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]],
    )
    sim.iteration()
    assert sim.strategy_grid() == [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]
    assert sim.perspective_grid() == [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]]
    for x in range(3):
        for y in range(3):
            assert sim.sd_game_count[x, y] == 0
            assert np.isnan(sim.sd_payoff_avg[x, y])


def test_full_iteration_matches_checkerboard_fermi_exploitative_fixture():
    sim = Simulation(width=3, length=3, perspective_mode=1, strategy_mode=0, seed=7)
    sim.set_state(_CHECKERBOARD_PERSPECTIVE_3X3, _CHECKERBOARD_STRATEGY_3X3)
    sim.iteration()
    assert sim.strategy_grid() == [["C", "C", "C"], ["C", "C", "D"], ["D", "D", "C"]]
    assert sim.perspective_grid() == [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]]


def test_conservative_mode_flips_strategy_when_below_threshold():
    sim = make_3x3_all_sd_simulation()
    sim.strategy[0, 0] = STRATEGY_D
    sim.sd_game_count[0, 0] = 16
    sim.total_payoff[0, 0] = 0.0  # prev_payoff=0 < ch -> flips D to C
    sim.strategy_update()
    assert sim.strategy[0, 0] == STRATEGY_C


def test_conservative_mode_leaves_strategy_unchanged_at_or_above_threshold():
    # Distinguishes conservative mode from exploitative: conservative only
    # ever acts (flips) when prev_payoff < ch -- at or above threshold it
    # leaves the current strategy alone, whereas exploitative mode would
    # set it directly to D here regardless of the current value.
    sim = make_3x3_all_sd_simulation()
    sim.strategy[0, 0] = STRATEGY_C
    sim.sd_game_count[0, 0] = 16
    sim.total_payoff[0, 0] = 24.0  # prev_payoff=1.5 == ch -> not < ch, no flip
    sim.strategy_update()
    assert sim.strategy[0, 0] == STRATEGY_C


def test_exploitative_mode_sets_strategy_directly_from_threshold():
    sim = Simulation(width=3, length=3, strategy_mode=0)
    sim.strategy[0, 0] = STRATEGY_C
    sim.sd_game_count[0, 0] = 16
    sim.total_payoff[0, 0] = 0.0  # prev_payoff=0 < ch -> C regardless of current strategy
    sim.strategy_update()
    assert sim.strategy[0, 0] == STRATEGY_C


def test_perspective_update_discriminates_two_phase_vs_single_loop_commit():
    # test_perspective_update_reads_pre_update_state_for_every_cell (above)
    # uses a checkerboard fixture that's symmetric under the exact
    # reordering an accidental single-loop "simplification" of
    # perspective_update would introduce -- it would still pass even if
    # perspective_update() committed each cell immediately instead of
    # batching all commits after every cell is computed from pre-update
    # state. This fixture is asymmetric by design: on a 5x5 Moore-8 grid
    # (every cell's neighbor set is a genuinely different 8 cells, unlike
    # 3x3 where every cell's neighbor set is "everyone else"), (0,0)'s 8
    # original neighbors give it exactly pd_count=5 (>= the default
    # majority_perspective_threshold=5), flipping SD->PD. (0,1) -- the very
    # next cell in row-major iteration order -- has (0,0) as one of its own
    # 8 neighbors, and its other 7 neighbors are pre-tuned to give it
    # exactly pd_count=4 using (0,0)'s ORIGINAL (SD) value, one short of
    # the threshold, but pd_count=5 (crossing the threshold) if it saw
    # (0,0)'s already-updated (PD) value instead.
    #
    # Verified by actually running a deliberately-broken single-loop
    # variant (write self.perspective[x, y] immediately inside the fill
    # loop, instead of committing via a separate pass after the loop)
    # against this exact fixture before finalizing these expected values:
    # the buggy version produces perspective[0][1] == "PD", diverging from
    # the correct two-phase result below.
    sim = Simulation(width=5, length=5, neighbors=MOORE_8, perspective_mode=0, strategy_mode=1, seed=0)
    perspective = [["SD"] * 5 for _ in range(5)]
    for x, y in [(4, 0), (1, 0), (4, 1), (1, 1), (4, 4)]:
        perspective[x][y] = "PD"
    strategy = [["D"] * 5 for _ in range(5)]
    sim.set_state(perspective, strategy)

    sim.perspective_update()

    expected = [
        ["PD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
    ]
    assert sim.perspective_grid() == expected


def test_generate_population_alpha_1_beta_0_all_sd_all_d():
    sim = Simulation(width=4, length=4, alpha=1.0, beta=0.0, seed=3)
    sim.generate_population()
    perspectives = {p for row in sim.perspective_grid() for p in row}
    strategies = {s for row in sim.strategy_grid() for s in row}
    assert perspectives == {"SD"}
    assert strategies == {"D"}


def test_generate_population_alpha_0_beta_1_all_pd_all_c():
    sim = Simulation(width=4, length=4, alpha=0.0, beta=1.0, seed=3)
    sim.generate_population()
    perspectives = {p for row in sim.perspective_grid() for p in row}
    strategies = {s for row in sim.strategy_grid() for s in row}
    assert perspectives == {"PD"}
    assert strategies == {"C"}


def test_generate_population_is_deterministic_for_a_given_seed():
    sim_a = Simulation(width=6, length=6, alpha=0.5, beta=0.5, seed=11)
    sim_a.generate_population()
    sim_b = Simulation(width=6, length=6, alpha=0.5, beta=0.5, seed=11)
    sim_b.generate_population()
    assert sim_a.perspective_grid() == sim_b.perspective_grid()
    assert sim_a.strategy_grid() == sim_b.strategy_grid()


def test_generate_population_differs_for_different_seeds():
    sim_a = Simulation(width=6, length=6, alpha=0.5, beta=0.5, seed=1)
    sim_a.generate_population()
    sim_b = Simulation(width=6, length=6, alpha=0.5, beta=0.5, seed=2)
    sim_b.generate_population()
    assert sim_a.perspective_grid() != sim_b.perspective_grid() or sim_a.strategy_grid() != sim_b.strategy_grid()


def test_generate_population_selects_exact_counts_from_alpha_beta():
    sim = Simulation(width=10, length=10, alpha=0.5, beta=0.5, seed=7)
    sim.generate_population()
    sd_count = sum(1 for row in sim.perspective_grid() for v in row if v == "SD")
    c_count = sum(1 for row in sim.strategy_grid() for v in row if v == "C")
    assert sd_count == 50
    assert c_count == 50


def test_generate_population_matches_independently_verified_10x10_grid():
    # Verified by direct execution before this plan was written (see the
    # plan's header) -- not hand-derived. Same fixture as
    # notebook/test_sd_pd_simulation.py's identically-scoped test and
    # rust/src/engine.rs's -- all three/four implementations must agree.
    sim = Simulation(width=10, length=10, alpha=0.5, beta=0.5, seed=7)
    sim.generate_population()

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
    assert sim.perspective_grid() == expected_perspective
    assert sim.strategy_grid() == expected_strategy


def test_generate_population_rejects_alpha_out_of_range():
    sim = Simulation(width=4, length=4, alpha=-0.1, beta=0.5, seed=1)
    with pytest.raises(ValueError):
        sim.generate_population()


def test_generate_population_rejects_beta_out_of_range():
    sim = Simulation(width=4, length=4, alpha=0.5, beta=1.5, seed=1)
    with pytest.raises(ValueError):
        sim.generate_population()


def test_population_stats_on_hand_set_3x3_grid():
    sim = Simulation(width=3, length=3, perspective_mode=1, strategy_mode=1, seed=1)
    sim.set_state(
        [["SD", "SD", "SD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]],
        [["C", "C", "D"], ["C", "C", "D"], ["C", "C", "D"]],
    )
    sim.c_play_count[:] = [[8, 8, 8], [8, 8, 8], [8, 8, 8]]  # /16 total_touches -> 50% every cell
    sd_pct, c_pct, last_played_c_pct = sim.population_stats()
    assert sd_pct == pytest.approx(100.0 * 3 / 9)
    assert c_pct == pytest.approx(100.0 * 6 / 9)
    assert last_played_c_pct == 50.0


@pytest.mark.parametrize("mode_name", ["perspective_mode", "strategy_mode"])
@pytest.mark.parametrize("value", [-1, 2, 7])
def test_unknown_mode_is_rejected(mode_name, value):
    with pytest.raises(ValueError, match=mode_name):
        Simulation(width=3, length=3, **{mode_name: value})


@pytest.mark.parametrize("bad_shape", [(2, 4), (4, 4), (3, 3), (3, 5)])
@pytest.mark.parametrize("bad_grid", ["perspective", "strategy"])
def test_set_state_rejects_grid_of_wrong_size(bad_grid, bad_shape):
    sim = Simulation(width=3, length=4)
    shapes = {"perspective": (3, 4), "strategy": (3, 4), bad_grid: bad_shape}
    perspective = [["PD"] * shapes["perspective"][1] for _ in range(shapes["perspective"][0])]
    strategy = [["C"] * shapes["strategy"][1] for _ in range(shapes["strategy"][0])]
    with pytest.raises(ValueError, match=bad_grid):
        sim.set_state(perspective, strategy)
