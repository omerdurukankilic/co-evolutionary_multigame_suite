"""Sweep driver: runs a cross-validated sweep over (alpha, beta) points
and writes per-iteration aggregated population stats to a tidy CSV, or
records full grid snapshots for a single (alpha, beta) config at chosen
steps.

Generic over the simulation class and its population-init method --
both accepted as explicit arguments rather than hardcoded imports -- so
this file's source is reusable verbatim by notebook/build_notebook.py,
which inlines it and calls these functions with the notebook's own
SD_PD_Simulation class and its agent_matrix_init() method. See
docs/superpowers/specs/2026-08-15-results-plotting-design.md.
"""
import csv
import json


def run_sweep(simulation_class, init_population, width, length, neighbors, points,
              ntrain, ncross, seed_base, perspective_mode, strategy_mode, output_path):
    """points: list of (alpha, beta) tuples. Writes one CSV row per
    (alpha, beta, iteration) with the across-replicate mean of
    population_stats(), for iterations 0..ntrain inclusive. Raw
    per-replicate series are never written -- only the mean."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "beta", "iteration",
                          "sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"])
        for alpha, beta in points:
            sums = [[0.0, 0.0, 0.0] for _ in range(ntrain + 1)]
            for cross_index in range(ncross):
                sim = simulation_class(
                    width=width, length=length, alpha=alpha, beta=beta, neighbors=neighbors,
                    perspective_mode=perspective_mode, strategy_mode=strategy_mode,
                    seed=seed_base + cross_index,
                )
                init_population(sim)
                stats = sim.population_stats()
                for k in range(3):
                    sums[0][k] += stats[k]
                for i in range(1, ntrain + 1):
                    sim.iteration()
                    stats = sim.population_stats()
                    for k in range(3):
                        sums[i][k] += stats[k]
            for i in range(ntrain + 1):
                means = [s / ncross for s in sums[i]]
                writer.writerow([alpha, beta, i, *means])


def run_snapshot_run(simulation_class, init_population, width, length, neighbors, alpha, beta,
                      ntrain, seed, perspective_mode, strategy_mode, steps, output_path):
    """Single representative run (no cross-validation -- the original's
    Fig. 4 was never cross-validated either). Records full
    perspective/strategy grids at each iteration index in `steps`."""
    sim = simulation_class(
        width=width, length=length, alpha=alpha, beta=beta, neighbors=neighbors,
        perspective_mode=perspective_mode, strategy_mode=strategy_mode, seed=seed,
    )
    init_population(sim)
    recorded = []
    if 0 in steps:
        recorded.append({"step": 0, "perspective": sim.perspective_grid(), "strategy": sim.strategy_grid()})
    for i in range(1, ntrain + 1):
        sim.iteration()
        if i in steps:
            recorded.append({"step": i, "perspective": sim.perspective_grid(), "strategy": sim.strategy_grid()})

    with open(output_path, "w") as f:
        json.dump({
            "alpha": alpha, "beta": beta, "width": width, "length": length,
            "ntrain": ntrain, "seed": seed, "steps": recorded,
        }, f, indent=2)
