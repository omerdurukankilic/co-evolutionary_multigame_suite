"""Named backends the parity suite checks fixtures against. `notebook` is real
today (wraps Phase A's oracle). `python` and `rust` are stubs that skip every
case they're asked to run, via pytest.skip, until Phases C and D exist -- at
that point, replace only this file's PythonBackend/RustBackend bodies with a
real implementation; no test code changes.

Interface each backend must implement:
    run(input_spec: dict) -> dict  # same shape as a fixture's "expected" block,
                                     # or calls pytest.skip(...) if unavailable.
"""
import numpy as np
import pytest

from engine import Simulation
from oracle import run_case as _run_notebook_case


class NotebookBackend:
    def run(self, input_spec: dict) -> dict:
        return _run_notebook_case(input_spec)


class PythonBackend:
    """Phase C's generic engine (python/engine.py). Constructs a
    Simulation with the fixture's grid/topology/mode/seed, loads its
    initial perspective/strategy via set_state, runs one iteration, and
    translates the SoA result back into this suite's fixture schema
    (field4 = sd_game_count, field3_after_avg = sd_payoff_avg with its
    NaN sentinel mapped to JSON null) -- the same translation
    notebook/oracle.py does for the notebook backend.
    """
    def run(self, input_spec: dict) -> dict:
        sim = Simulation(
            width=input_spec["width"],
            length=input_spec["length"],
            neighbors=input_spec["neighbors"],
            perspective_mode=input_spec["perspective_mode"],
            strategy_mode=input_spec["strategy_mode"],
            seed=input_spec["seed"],
        )
        sim.set_state(input_spec["initial_perspective"], input_spec["initial_strategy"])
        sim.iteration()

        return {
            "grid": sim.strategy_grid(),
            "perspective": sim.perspective_grid(),
            "field4": [[float(sim.sd_game_count[x, y]) for y in range(sim.length)]
                       for x in range(sim.width)],
            "field3_after_avg": [
                [None if np.isnan(sim.sd_payoff_avg[x, y]) else float(sim.sd_payoff_avg[x, y])
                 for y in range(sim.length)]
                for x in range(sim.width)
            ],
        }


class RustBackend:
    """Phase D's Rust CLI. Not implemented yet -- see spec Section 8.

    Expected interface once Phase D exists: a `rust/target/release/sim-rs`
    (or similar) binary accepting `--config <path> --seed <n> --out <path>`,
    writing JSON output in this fixture's `expected` shape. Phase D's own
    plan should either conform to this or update this backend (and this
    comment) to match whatever interface it actually lands on.
    """
    def run(self, input_spec: dict) -> dict:
        pytest.skip("Phase D's rust/ binary does not exist yet")


BACKENDS = {
    "notebook": NotebookBackend(),
    "python": PythonBackend(),
    "rust": RustBackend(),
}
