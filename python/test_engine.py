import pytest

from engine import Simulation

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
