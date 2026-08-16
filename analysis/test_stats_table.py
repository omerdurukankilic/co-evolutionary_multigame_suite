import csv
import math

import pytest

from stats_table import compute_stats_table

_Z_95 = 1.9599639845400545


def test_compute_stats_table_matches_hand_computed_values(tmp_path):
    csv_path = tmp_path / "sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "beta", "iteration",
                          "sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"])
        for i, (pers, last) in enumerate([(50.0, 40.0), (52.0, 42.0), (48.0, 38.0), (50.0, 40.0), (50.0, 40.0)]):
            writer.writerow([0.5, 0.4, i, pers, 0.0, last])

    results = compute_stats_table(str(csv_path), [(0.5, 0.4)], n=5)
    assert len(results) == 1
    r = results[0]

    assert r["pers_mean"] == pytest.approx(50.0)
    assert r["pers_std"] == pytest.approx(math.sqrt(2))  # sample stdev of [50,52,48,50,50]
    assert r["last_mean"] == pytest.approx(40.0)
    assert r["last_std"] == pytest.approx(math.sqrt(2))  # same shape of deviations, [40,42,38,40,40]

    expected_pers_se = _Z_95 * math.sqrt(2) / math.sqrt(5)
    assert r["pers_ci_lower"] == pytest.approx(50.0 - expected_pers_se)
    assert r["pers_ci_upper"] == pytest.approx(50.0 + expected_pers_se)


def test_compute_stats_table_raises_when_fewer_rows_than_window(tmp_path):
    csv_path = tmp_path / "sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "beta", "iteration",
                          "sd_perspective_pct", "c_strategy_pct", "last_played_c_pct"])
        writer.writerow([0.5, 0.4, 0, 50.0, 0.0, 40.0])

    with pytest.raises(ValueError, match="only 1 rows, need >= 5"):
        compute_stats_table(str(csv_path), [(0.5, 0.4)], n=5)
