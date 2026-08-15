"""Named backends the parity suite checks fixtures against. `notebook` (Phase A's
oracle), `python` (Phase C's engine), and `rust` (Phase D's sim-rs CLI) are all
real.

Interface each backend must implement:
    run(input_spec: dict) -> dict  # same shape as a fixture's "expected" block,
                                     # or calls pytest.skip(...) if unavailable.
"""
import json
import subprocess
import tempfile
from pathlib import Path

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
    """Phase D's Rust CLI (rust/target/release/sim-rs). Writes the
    fixture's input block to a temp JSON file, invokes the binary with
    --input/--output, and reads back the result JSON -- already in this
    suite's fixture schema, since sim-rs writes that shape directly (no
    translation needed here, unlike PythonBackend/NotebookBackend which
    translate from each engine's own internal representation).
    """
    _BINARY = Path(__file__).resolve().parent.parent.parent / "rust" / "target" / "release" / "sim-rs"

    def run(self, input_spec: dict) -> dict:
        if not self._BINARY.exists():
            pytest.skip(f"{self._BINARY} not built -- run `cargo build --release` in rust/")
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "input.json"
            output_path = Path(tmp) / "output.json"
            input_path.write_text(json.dumps(input_spec))
            subprocess.run(
                [str(self._BINARY), "--input", str(input_path), "--output", str(output_path)],
                check=True,
                timeout=30,
            )
            return json.loads(output_path.read_text())


BACKENDS = {
    "notebook": NotebookBackend(),
    "python": PythonBackend(),
    "rust": RustBackend(),
}
