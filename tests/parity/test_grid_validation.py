"""Construction-time validation for the total_touches aliasing precondition
(spec Section 5.1), targeting python/engine.py's Simulation class -- see
backends.py's PythonBackend for how the parity suite itself constructs one.
"""
import pytest

import engine

MOORE_8 = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]
VON_NEUMANN_4 = [[-1, 0], [1, 0], [0, -1], [0, 1]]


def test_2x2_grid_with_moore8_neighbors_is_rejected():
    # Moore-8 offsets 1 and -1 both reduce to residue 1 mod 2 -- two distinct
    # offsets alias to the same physical cell, so total_touches = 2*8 would
    # silently overcount if this weren't rejected at construction time.
    with pytest.raises(ValueError):
        engine.Simulation(width=2, length=2, neighbors=MOORE_8)


def test_3x3_grid_with_moore8_neighbors_is_accepted():
    # This is exactly the boundary case spec Section 5.1 describes: Moore-8
    # offsets reduce mod 3 to the 8 nonzero residue pairs with zero
    # collisions, so 3x3 is the smallest grid where Moore-8 is valid.
    sim = engine.Simulation(width=3, length=3, neighbors=MOORE_8)
    assert sim.total_touches == 16


def test_2x2_grid_with_von_neumann4_neighbors_is_rejected():
    # Von Neumann-4 offsets -1 and 1 also alias mod 2, same root cause as
    # the Moore-8 case above -- confirms the validation isn't hardcoded to
    # one specific neighbor list.
    with pytest.raises(ValueError):
        engine.Simulation(width=2, length=2, neighbors=VON_NEUMANN_4)


def test_3x3_grid_with_von_neumann4_neighbors_is_accepted():
    sim = engine.Simulation(width=3, length=3, neighbors=VON_NEUMANN_4)
    assert sim.total_touches == 8
