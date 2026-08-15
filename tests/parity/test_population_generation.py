# tests/parity/test_population_generation.py
"""Cross-implementation acceptance for generate_population()/agent_matrix_init()
-- see docs/superpowers/specs/2026-08-15-keyed-population-generation.md.
Checks notebook, python/engine.py, and rust/sim-rs (via CLI, --iterations 0)
agree bit-exact on population generation alone, before any iteration() runs.
(rust/pysim/ is verified separately, against the same fixture, in its own
test_pysim.py -- it wraps the identical Rust core exercised here via the
CLI, so re-checking it through this suite too would be redundant.)
"""
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from sd_pd_simulation import SD_PD_Simulation
from engine import Simulation

RUST_BINARY = Path(__file__).resolve().parent.parent.parent / "rust" / "target" / "release" / "sim-rs"

MOORE_8 = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]


def notebook_population(width, length, alpha, beta, seed):
    sim = SD_PD_Simulation(width=width, length=length, alpha=alpha, beta=beta, seed=seed)
    sim.agent_matrix_init()
    perspective = [[str(sim.agent_matrix[r, c, 1]) for c in range(length)] for r in range(width)]
    strategy = [[str(sim.agent_matrix[r, c, 2]) for c in range(length)] for r in range(width)]
    return perspective, strategy


def python_population(width, length, alpha, beta, seed):
    sim = Simulation(width=width, length=length, alpha=alpha, beta=beta, seed=seed)
    sim.generate_population()
    return sim.perspective_grid(), sim.strategy_grid()


def rust_population(width, length, alpha, beta, seed):
    if not RUST_BINARY.exists():
        pytest.skip(f"{RUST_BINARY} not built -- run `cargo build --release` in rust/")
    input_spec = {
        "width": width, "length": length, "neighbors": MOORE_8,
        "perspective_mode": 0, "strategy_mode": 0, "seed": seed,
        "alpha": alpha, "beta": beta,
    }
    with tempfile.TemporaryDirectory() as tmp:
        input_path = Path(tmp) / "input.json"
        output_path = Path(tmp) / "output.json"
        input_path.write_text(json.dumps(input_spec))
        subprocess.run(
            [str(RUST_BINARY), "--input", str(input_path), "--output", str(output_path), "--iterations", "0"],
            check=True,
            timeout=30,
        )
        result = json.loads(output_path.read_text())
    return result["perspective"], result["grid"]


@pytest.mark.parametrize("width,length,alpha,beta,seed", [
    (4, 4, 1.0, 0.0, 3),
    (4, 4, 0.0, 1.0, 3),
    (10, 10, 0.5, 0.5, 7),
])
def test_all_backends_agree_on_generated_population(width, length, alpha, beta, seed):
    notebook_p, notebook_s = notebook_population(width, length, alpha, beta, seed)
    python_p, python_s = python_population(width, length, alpha, beta, seed)
    rust_p, rust_s = rust_population(width, length, alpha, beta, seed)

    assert notebook_p == python_p == rust_p, "perspective grids diverge across implementations"
    assert notebook_s == python_s == rust_s, "strategy grids diverge across implementations"
