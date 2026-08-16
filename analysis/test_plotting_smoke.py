"""Smoke tests only -- confirms the plotting functions run without
error and produce a non-empty file. No pixel-match/visual-output
assertions; see spec Section 6 for why."""
import csv
import json
import os

import pytest

from grid_snapshots import _encode_steps, _legend_labels, plot_grid_snapshots
from statmaps import plot_statmap


def test_plot_statmap_raises_clear_error_on_incomplete_grid(tmp_path):
    """A non-rectangular set of (alpha, beta) points -- e.g. an ad-hoc
    point list rather than a full linspace-style sweep -- used to raise
    a bare KeyError with no indication of what was missing or why."""
    csv_path = tmp_path / "sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "beta", "iteration",
                          "sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"])
        # 2x2 grid missing the (1.0, 1.0) corner.
        for alpha, beta in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]:
            writer.writerow([alpha, beta, 0, 50.0, 50.0, 50.0])

    output_path = tmp_path / "statmap.png"
    with pytest.raises(ValueError, match=r"missing.*\(1\.0, 1\.0\)"):
        plot_statmap(str(csv_path), "cooperate-strategy", str(output_path))
    assert not output_path.exists()


def test_plot_statmap_produces_a_nonempty_png(tmp_path):
    csv_path = tmp_path / "sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "beta", "iteration",
                          "sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"])
        for alpha in (0.0, 0.5, 1.0):
            for beta in (0.0, 0.5, 1.0):
                writer.writerow([alpha, beta, 0, 50.0, 50.0, 50.0])

    output_path = tmp_path / "statmap.png"
    plot_statmap(str(csv_path), "cooperate-strategy", str(output_path))
    assert output_path.exists()
    assert os.path.getsize(output_path) > 0


def test_plot_grid_snapshots_produces_a_nonempty_png(tmp_path):
    snapshot_path = tmp_path / "snap.json"
    with open(snapshot_path, "w") as f:
        json.dump({
            "alpha": 0.5, "beta": 0.5, "width": 2, "length": 2, "ntrain": 1, "seed": 1,
            "steps": [
                # Step 0 deliberately has FEWER categories than step 1 (only
                # SD-C/SD-D show up here). If the legend were ever built
                # from step 0 alone again, this ordering would surface it --
                # unlike the original fixture, where step 0 happened to be a
                # superset of step 1 and hid the bug.
                {"step": 0, "perspective": [["SD", "SD"], ["SD", "SD"]],
                 "strategy": [["C", "C"], ["C", "D"]]},
                {"step": 1, "perspective": [["PD", "SD"], ["SD", "SD"]],
                 "strategy": [["D", "C"], ["C", "D"]]},
            ],
        }, f)

    output_path = tmp_path / "snapshots.png"
    plot_grid_snapshots(str(snapshot_path), str(output_path))
    assert output_path.exists()
    assert os.path.getsize(output_path) > 0


def test_legend_labels_cover_categories_only_present_in_a_later_panel():
    """Regression test for the legend-from-first-panel-only bug: the label
    set must be the union across all panels, not just panel 0's."""
    steps = [
        {"step": 0, "perspective": [["SD"]], "strategy": [["C"]]},  # SD-C only
        {"step": 1, "perspective": [["PD", "PD"], ["SD", "SD"]],
         "strategy": [["D", "C"], ["D", "C"]]},  # PD-D, PD-C, SD-D, SD-C
    ]

    encoded_grids = _encode_steps(steps)
    labels, all_values = _legend_labels(encoded_grids)

    assert set(labels) == {"PD-D", "PD-C", "SD-D", "SD-C"}
    assert len(labels) == len(all_values) == 4
