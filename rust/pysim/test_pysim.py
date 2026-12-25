"""Validates the PyO3 binding (pysim) against the same golden fixtures
every other backend in tests/parity/ is checked against, plus the
construction-time validation and two-phase perspective_update tests
already established for python/engine.py and rust/src/engine.rs.

This is a standalone verification suite for the binding itself -- it does
not modify or extend tests/parity/'s own harness (see spec Section 3/10:
PyO3 bindings are deferred-not-precluded, added as a thin wrapper over the
existing sim-rs core; this file exists to prove the wrapper is faithful,
not to become a fourth parity backend on its own).

Run after rebuilding the extension:

    uv run maturin develop --release --uv
    uv run pytest test_pysim.py -v

See rust/pysim/README.md for why pyproject.toml sets
[tool.uv] package = false: without it, plain `uv run pytest` would silently
reinstall a stale compiled extension over whatever `maturin develop` just
built, causing spurious AttributeErrors on newly-added Rust methods.
"""
import json
from pathlib import Path

import pytest

import pysim

GOLDEN_DIR = Path(__file__).resolve().parent.parent.parent / "tests" / "parity" / "golden"
FIXTURE_PATHS = sorted(GOLDEN_DIR.glob("*.json"))

MOORE_8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
VON_NEUMANN_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def run_case(input_spec: dict) -> dict:
    sim = pysim.Simulation(
        input_spec["width"],
        input_spec["length"],
        [tuple(n) for n in input_spec["neighbors"]],
        input_spec["perspective_mode"],
        input_spec["strategy_mode"],
        input_spec["seed"],
    )
    sim.set_state(input_spec["initial_perspective"], input_spec["initial_strategy"])
    sim.iteration()
    return {
        "grid": sim.strategy_grid(),
        "perspective": sim.perspective_grid(),
        "field4": sim.sd_game_count_grid(),
        "field3_after_avg": sim.sd_payoff_avg_grid(),
    }


@pytest.mark.parametrize("fixture_path", FIXTURE_PATHS, ids=lambda p: p.stem)
def test_pysim_matches_golden_fixture(fixture_path):
    with open(fixture_path) as f:
        fixture = json.load(f)
    assert run_case(fixture["input"]) == fixture["expected"]


def test_2x2_grid_with_moore8_neighbors_is_rejected():
    with pytest.raises(ValueError):
        pysim.Simulation(2, 2, MOORE_8, 0, 0, 0)


def test_3x3_grid_with_moore8_neighbors_is_accepted():
    sim = pysim.Simulation(3, 3, MOORE_8, 0, 0, 0)
    assert sim.width == 3 and sim.length == 3


def test_2x2_grid_with_von_neumann4_neighbors_is_rejected():
    with pytest.raises(ValueError):
        pysim.Simulation(2, 2, VON_NEUMANN_4, 0, 0, 0)


def test_invalid_perspective_string_raises_value_error():
    sim = pysim.Simulation(3, 3, MOORE_8, 1, 1, 0)
    with pytest.raises(ValueError):
        sim.set_state([["xx", "SD", "SD"], ["SD"] * 3, ["SD"] * 3], [["D"] * 3] * 3)


def test_perspective_update_discriminates_two_phase_vs_single_loop_commit():
    # Same asymmetric fixture used in python/test_engine.py and
    # rust/src/engine.rs (see those files' identically-named test for the
    # full derivation and mutation-testing verification) -- included here
    # too since this binding wraps sim-rs's iteration(), which calls the
    # same perspective_update() this fixture is designed to discriminate.
    sim = pysim.Simulation(5, 5, MOORE_8, 0, 1, 0)
    perspective = [["SD"] * 5 for _ in range(5)]
    for x, y in [(4, 0), (1, 0), (4, 1), (1, 1), (4, 4)]:
        perspective[x][y] = "PD"
    strategy = [["D"] * 5 for _ in range(5)]
    sim.set_state(perspective, strategy)
    sim.iteration()

    expected_perspective = [
        ["PD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
        ["SD", "SD", "SD", "SD", "SD"],
    ]
    assert sim.perspective_grid() == expected_perspective


def test_generate_population_matches_independently_verified_10x10_grid():
    # Same fixture as notebook/python/rust-core's identically-scoped
    # tests -- see docs/superpowers/specs/2026-08-15-keyed-population-generation.md.
    sim = pysim.Simulation(10, 10, MOORE_8, 0, 0, 7)
    sim.generate_population(0.5, 0.5)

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


def test_generate_population_alpha_1_beta_0_all_sd_all_d():
    sim = pysim.Simulation(4, 4, MOORE_8, 0, 0, 3)
    sim.generate_population(1.0, 0.0)
    assert all(v == "SD" for row in sim.perspective_grid() for v in row)
    assert all(v == "D" for row in sim.strategy_grid() for v in row)


def test_generate_population_rejects_alpha_out_of_range():
    sim = pysim.Simulation(4, 4, MOORE_8, 0, 0, 1)
    with pytest.raises(ValueError):
        sim.generate_population(-0.1, 0.5)


@pytest.mark.parametrize("perspective_mode,strategy_mode", [(2, 0), (0, 2)])
def test_unknown_mode_is_rejected(perspective_mode, strategy_mode):
    with pytest.raises(ValueError, match="mode must be 0 or 1"):
        pysim.Simulation(4, 4, MOORE_8, perspective_mode, strategy_mode, 1)


def test_set_state_rejects_grid_of_wrong_size():
    sim = pysim.Simulation(3, 3, MOORE_8, 0, 0, 1)
    with pytest.raises(ValueError, match="perspective"):
        sim.set_state([["PD"]], [["C"] * 3] * 3)
