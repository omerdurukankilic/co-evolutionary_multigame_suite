"""Cross-implementation check for the sweep driver introduced in
docs/superpowers/specs/2026-08-15-results-plotting-design.md. Standalone
-- doesn't modify backends.py, following test_population_generation.py's
precedent (this isn't a per-fixture oracle check like the rest of this
suite, it's a small comparison of python/sweep.py's and
rust/src/bin/sweep.rs's output on the same tiny config)."""
import csv
import json
import subprocess
from pathlib import Path

import pytest

from sweep import run_sweep

RUST_SWEEP_BINARY = Path(__file__).resolve().parent.parent.parent / "rust" / "target" / "release" / "sweep"

MOORE_8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def _python_sweep_rows(tmp_path):
    from engine import Simulation
    output_path = tmp_path / "python_sweep.csv"
    run_sweep(
        simulation_class=Simulation,
        init_population=lambda sim: sim.generate_population(),
        width=4, length=4, neighbors=MOORE_8, points=[(0.5, 0.5), (0.2, 0.8)],
        ntrain=3, ncross=2, seed_base=5, perspective_mode=1, strategy_mode=1,
        output_path=str(output_path),
    )
    with open(output_path) as f:
        return list(csv.DictReader(f))


def _rust_sweep_rows(tmp_path):
    if not RUST_SWEEP_BINARY.exists():
        pytest.skip(f"{RUST_SWEEP_BINARY} not built -- run `cargo build --release` in rust/")
    config_path = tmp_path / "rust_config.json"
    output_path = tmp_path / "rust_sweep.csv"
    config = {
        "width": 4, "length": 4, "neighbors": MOORE_8,
        "perspective_mode": 1, "strategy_mode": 1,
        "ntrain": 3, "ncross": 2, "seed_base": 5,
        "points": [[0.5, 0.5], [0.2, 0.8]],
        "output_csv": str(output_path),
    }
    config_path.write_text(json.dumps(config))
    subprocess.run([str(RUST_SWEEP_BINARY), "--config", str(config_path)], check=True, timeout=30)
    with open(output_path) as f:
        return list(csv.DictReader(f))


def test_python_and_rust_sweep_produce_identical_output(tmp_path):
    python_rows = _python_sweep_rows(tmp_path)
    rust_rows = _rust_sweep_rows(tmp_path)

    assert len(python_rows) == len(rust_rows)
    for py_row, rs_row in zip(python_rows, rust_rows):
        assert float(py_row["alpha"]) == float(rs_row["alpha"])
        assert float(py_row["beta"]) == float(rs_row["beta"])
        assert int(py_row["iteration"]) == int(rs_row["iteration"])
        for col in ("sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"):
            assert float(py_row[col]) == float(rs_row[col])
