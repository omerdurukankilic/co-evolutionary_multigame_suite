"""Tests for sweep.py's run_sweep/run_snapshot_run against python/engine.py's
Simulation. See docs/superpowers/specs/2026-08-15-results-plotting-design.md."""
import csv
import json

from engine import Simulation
from sweep import run_sweep, run_snapshot_run

MOORE_8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def test_run_sweep_writes_expected_header_and_row_count(tmp_path):
    output_path = tmp_path / "sweep.csv"
    run_sweep(
        simulation_class=Simulation,
        init_population=lambda sim: sim.generate_population(),
        width=3, length=3, neighbors=MOORE_8, points=[(0.5, 0.5), (1.0, 0.0)],
        ntrain=2, ncross=2, seed_base=1, perspective_mode=1, strategy_mode=1,
        output_path=str(output_path),
    )
    with open(output_path) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["alpha", "beta", "iteration",
                        "sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"]
    assert len(rows) == 1 + 2 * 3  # 2 points x (ntrain+1)=3 rows each


def test_run_sweep_with_ncross_1_ntrain_0_matches_direct_population_stats(tmp_path):
    output_path = tmp_path / "sweep.csv"
    run_sweep(
        simulation_class=Simulation,
        init_population=lambda sim: sim.generate_population(),
        width=3, length=3, neighbors=MOORE_8, points=[(0.5, 0.5)],
        ntrain=0, ncross=1, seed_base=7, perspective_mode=1, strategy_mode=1,
        output_path=str(output_path),
    )
    direct_sim = Simulation(width=3, length=3, alpha=0.5, beta=0.5, neighbors=MOORE_8,
                             perspective_mode=1, strategy_mode=1, seed=7)
    direct_sim.generate_population()
    expected = direct_sim.population_stats()

    with open(output_path) as f:
        rows = list(csv.reader(f))
    row = rows[1]
    assert float(row[0]) == 0.5 and float(row[1]) == 0.5 and int(row[2]) == 0
    assert [float(row[3]), float(row[4]), float(row[5])] == list(expected)


def test_run_sweep_with_ncross_2_averages_two_distinct_replicates(tmp_path):
    # ntrain=0 can't exercise this: population_stats() right after
    # generate_population() is fully determined by alpha/beta/width/length
    # (sd_pct and c_pct are exact counts, and last_played_c_pct is 0.0
    # before any game is played), so two replicates would always match
    # regardless of seed -- no seed_base choice fixes that. One iteration
    # of actual play makes payoffs (and thus all three stats) genuinely
    # seed-dependent, which is what's needed to catch a mis-indexed
    # accumulator in the cross-replicate averaging.
    output_path = tmp_path / "sweep.csv"
    run_sweep(
        simulation_class=Simulation,
        init_population=lambda sim: sim.generate_population(),
        width=4, length=4, neighbors=MOORE_8, points=[(0.5, 0.5)],
        ntrain=1, ncross=2, seed_base=10, perspective_mode=1, strategy_mode=1,
        output_path=str(output_path),
    )
    direct_a = Simulation(width=4, length=4, alpha=0.5, beta=0.5, neighbors=MOORE_8,
                           perspective_mode=1, strategy_mode=1, seed=10)
    direct_a.generate_population()
    direct_a.iteration()
    stats_a = direct_a.population_stats()

    direct_b = Simulation(width=4, length=4, alpha=0.5, beta=0.5, neighbors=MOORE_8,
                           perspective_mode=1, strategy_mode=1, seed=11)
    direct_b.generate_population()
    direct_b.iteration()
    stats_b = direct_b.population_stats()

    # Sanity: the two replicates must actually differ, or this test
    # wouldn't be exercising the averaging logic at all.
    assert stats_a != stats_b

    expected_mean = [(a + b) / 2 for a, b in zip(stats_a, stats_b)]
    with open(output_path) as f:
        rows = list(csv.reader(f))
    row = rows[2]  # iteration=1 row (rows[1] is iteration=0, pre-play)
    assert int(row[2]) == 1
    assert [float(row[3]), float(row[4]), float(row[5])] == expected_mean


def test_run_snapshot_run_records_only_requested_steps(tmp_path):
    output_path = tmp_path / "snap.json"
    run_snapshot_run(
        simulation_class=Simulation,
        init_population=lambda sim: sim.generate_population(),
        width=3, length=3, neighbors=MOORE_8, alpha=0.5, beta=0.5,
        ntrain=3, seed=7, perspective_mode=1, strategy_mode=1,
        steps=[0, 2, 3], output_path=str(output_path),
    )
    with open(output_path) as f:
        data = json.load(f)
    assert data["alpha"] == 0.5 and data["beta"] == 0.5
    assert [s["step"] for s in data["steps"]] == [0, 2, 3]
    assert len(data["steps"][0]["perspective"]) == 3
    assert len(data["steps"][0]["perspective"][0]) == 3
