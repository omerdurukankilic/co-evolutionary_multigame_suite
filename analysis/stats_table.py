"""Mean/std/95%-CI over the last `n` iterations of a sweep CSV's
(already cross-averaged) trajectory, for a caller-given list of
(alpha, beta) points. Uses a corrected two-sided 95% CI formula, not the
original study's mislabeled ~90% one -- see
docs/superpowers/specs/2026-08-15-results-plotting-design.md Section 4.
"""
import csv
import math

# z = norm.ppf(0.975), the two-sided 95% critical value. Hardcoded rather
# than pulling in scipy for one constant; matches
# scipy.stats.norm.ppf(0.975) to float precision.
_Z_95 = 1.9599639845400545


def compute_stats_table(sweep_csv_path, points, n=100):
    rows_by_point = {}
    with open(sweep_csv_path) as f:
        for row in csv.DictReader(f):
            key = (round(float(row["alpha"]), 10), round(float(row["beta"]), 10))
            rows_by_point.setdefault(key, []).append(row)

    results = []
    for alpha, beta in points:
        key = (round(alpha, 10), round(beta, 10))
        if key not in rows_by_point:
            raise ValueError(f"sweep CSV has no rows for (alpha={alpha}, beta={beta})")
        rows = sorted(rows_by_point[key], key=lambda r: int(r["iteration"]))
        window = rows[-n:]
        if len(window) < n:
            raise ValueError(f"(alpha={alpha}, beta={beta}) has only {len(window)} rows, need >= {n}")

        def _mean_std(field):
            values = [float(r[field]) for r in window]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            return mean, math.sqrt(variance)

        pers_mean, pers_std = _mean_std("sd_perspective_pct")
        last_mean, last_std = _mean_std("last_played_c_pct")
        pers_se = _Z_95 * pers_std / math.sqrt(len(window))
        last_se = _Z_95 * last_std / math.sqrt(len(window))

        results.append({
            "alpha": alpha, "beta": beta,
            "pers_mean": pers_mean, "pers_std": pers_std,
            "pers_ci_lower": pers_mean - pers_se, "pers_ci_upper": pers_mean + pers_se,
            "last_mean": last_mean, "last_std": last_std,
            "last_ci_lower": last_mean - last_se, "last_ci_upper": last_mean + last_se,
        })
    return results


def write_stats_table(sweep_csv_path, points, output_path, n=100):
    results = compute_stats_table(sweep_csv_path, points, n=n)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "alpha", "beta", "pers_mean", "pers_std", "pers_ci_lower", "pers_ci_upper",
            "last_mean", "last_std", "last_ci_lower", "last_ci_upper",
        ])
        writer.writeheader()
        writer.writerows(results)
