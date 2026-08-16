"""Loads sweep CSVs and snapshot JSONs into plain structures for the
plotting/stats modules. Named io_utils.py, not io.py, to avoid shadowing
Python's stdlib io module. See
docs/superpowers/specs/2026-08-15-results-plotting-design.md.
"""
import csv
import json


def load_sweep_csv(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append({
                "alpha": float(row["alpha"]),
                "beta": float(row["beta"]),
                "iteration": int(row["iteration"]),
                "sd_perspective_pct": float(row["sd_perspective_pct"]),
                "c_strategy_pct": float(row["c_strategy_pct"]),
                "last_played_c_pct": float(row["last_played_c_pct"]),
            })
    return rows


def final_iteration_by_point(rows):
    """One row per (alpha, beta): the row with the max iteration index
    for that point."""
    best = {}
    for row in rows:
        key = (row["alpha"], row["beta"])
        if key not in best or row["iteration"] > best[key]["iteration"]:
            best[key] = row
    return best


def load_snapshot_json(path):
    with open(path) as f:
        return json.load(f)
