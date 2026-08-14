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
