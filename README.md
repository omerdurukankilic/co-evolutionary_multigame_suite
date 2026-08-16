# 2-Player Cooperation

A co-evolutionary agent-based simulation of cooperation in a mixed
Prisoner's Dilemma (PD) / Snowdrift (SD) multigame, implemented
independently in three languages — a reference notebook, a Python
package, and a Rust package — kept in verified, bit-exact agreement with
each other via an automated cross-implementation test suite.

The model itself is drawn from Kılıç & Kılıç, "Promotion of cooperation
in a co-evolutionary pragmatic agent multigame environment," *Physics
Letters A* 533 (2025) 130197. This repository is an independent
implementation of that model, corrected and extended (see below) —
not the paper's original code.

## The model

Agents sit on a toroidal 2D grid and interact with their 8 nearest
(Moore) neighbors. Each agent has two evolving traits:

- a **perspective** — whether it perceives its interactions as a PD game
  or an SD game
- a **strategy** — whether it currently Cooperates (C) or Defects (D)

Each iteration, every agent plays its decided game with each neighbor,
earns a payoff, and then both traits update based on that payoff — a
perspective update (majority vote among neighbors, optionally
Fermi-weighted by relative payoff) and a strategy update (switch if the
agent's own payoff falls below a success threshold). Two parameters,
`alpha` and `beta`, control the *initial* population split: `alpha` is
the fraction starting with an SD perspective, `beta` the fraction
starting as cooperators.

The success threshold used in the strategy update is:

```
V = (1 / touches) * (g * E[Payoff_SD] + (touches - g) * E[Payoff_PD])
```

where `g` is the number of SD games an agent has played this iteration
and `touches` is how many game-interactions it has that iteration. Note:
this repo's `touches` counts every interaction an agent takes part in,
whether it initiated it or a neighbor did (2 per neighbor pair per
iteration) — this is *not* the same normalization basis the paper's
own equations use, and the difference is deliberate and documented, not
an oversight (see `docs/known-deviations-from-original-study.md`, kept
locally, not part of this public repo).

## Repository structure

| Directory | What it is |
|---|---|
| `notebook/` | The reference implementation — a corrected Jupyter notebook, generated from a tested `.py` source, used as the oracle the other two are checked against |
| `python/` | A generic, from-scratch Python port of the same model |
| `rust/` | A Rust port of the same model, built for speed at large parameter-sweep scale |
| `tests/parity/` | Cross-implementation test suite — every implementation must produce identical output for identical input |
| `analysis/` | Plotting and statistics module — turns a simulation sweep's raw output into figures and summary tables |

## Reproducibility

Every stochastic decision in every implementation is a deterministic,
keyed function of `(seed, context)` — there is no reliance on any
language's ambient/global random state. The same seed produces the same
population, the same game outcomes, and the same evolutionary trajectory
in all three implementations, verified continuously by the parity suite.

## Setup

**Prerequisites:**
- [uv](https://docs.astral.sh/uv/) — manages Python and its dependencies per subproject, nothing to install globally beyond `uv` itself
- Rust toolchain ([rustup](https://rustup.rs/)) — for `rust/`

**Get it running:**

```bash
git clone <this-repo-url>
cd 2-player-cooperation

# Each Python subproject is self-contained -- `uv sync` installs its
# exact pinned dependencies into its own .venv. Repeat for each:
for dir in notebook python tests/parity analysis; do
  (cd "$dir" && uv sync)
done

# Build the Rust package (debug build; use --release for real runs, see below)
cd rust && cargo build && cd ..
```

**Verify everything works** (each command's own test suite; all should pass):

```bash
(cd notebook && uv run pytest)
(cd python && uv run pytest)
(cd rust && cargo test)
(cd analysis && uv run pytest)

# Cross-implementation parity suite -- needs the Rust CLI built in release
# mode first, since it invokes the compiled binary directly
(cd rust && cargo build --release)
(cd tests/parity && uv run pytest)
```

## Usage

### Run one simulation (Rust CLI, fastest path)

```bash
cd rust
cargo build --release   # if not already built

cat > input.json <<'EOF'
{
  "width": 20, "length": 20,
  "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
  "perspective_mode": 1, "strategy_mode": 1, "seed": 1,
  "alpha": 0.5, "beta": 0.4
}
EOF

./target/release/sim-rs --input input.json --output output.json --iterations 50
```

`alpha`/`beta` generate a fresh random (seeded, reproducible) population.
To start from a specific grid instead, replace `alpha`/`beta` with
`initial_perspective`/`initial_strategy` — each a `width` x `length`
array of `"PD"`/`"SD"` and `"C"`/`"D"` strings. `output.json` contains the
resulting `grid` (strategy), `perspective`, and per-cell game statistics
after `--iterations` steps. `perspective_mode`/`strategy_mode` are `0` or
`1`, selecting the majority/exploitative vs. Fermi-weighted/conservative
update rule for each trait, respectively.

### Run a parameter sweep and plot the results

A sweep runs many seeded replicates across a grid of `alpha`/`beta`
starting points and tracks population-level statistics (not just one
grid's final state) at every step.

```bash
cd rust
cat > sweep_config.json <<'EOF'
{
  "width": 50, "length": 50,
  "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
  "perspective_mode": 1, "strategy_mode": 1,
  "ntrain": 100, "ncross": 10, "seed_base": 1,
  "points": [[0.0,0.0],[0.0,0.5],[0.0,1.0],[0.5,0.0],[0.5,0.5],[0.5,1.0],[1.0,0.0],[1.0,0.5],[1.0,1.0]],
  "output_csv": "sweep_output.csv",
  "snapshots": [
    {"alpha": 0.5, "beta": 0.5, "seed": 1, "steps": [0, 25, 50, 100],
     "output_json": "snapshot.json"}
  ]
}
EOF

cargo build --release --bin sweep
./target/release/sweep --config sweep_config.json
```

`points` is the list of `(alpha, beta)` starting configurations to sweep;
`ncross` is how many independent seeded replicates to average per point;
`ntrain` is how many steps to run each replicate. `output_csv` gets one
row per `(alpha, beta, step)` with the averaged statistics. The optional
`snapshots` list additionally dumps full grid state at specific steps for
specific configurations (useful for visualizing spatial pattern
formation, not just the summary numbers).

**`points` must form a complete rectangular grid** (every `alpha` value
paired with every `beta` value) if you're going to feed the output to
`plot_statmap` below — it plots a full alpha-by-beta heatmap and errors
on a missing combination. The example above is the smallest complete
grid (3 alpha values x 3 beta values = 9 points); a real sweep typically
uses more, e.g. 11x11 across 0.0-1.0 in steps of 0.1. `write_stats_table`
and `plot_grid_snapshots` don't have this restriction — they only look at
the specific configurations you name.

Then plot it:

```bash
cd ../analysis
uv run python -c "
from statmaps import plot_statmap
from grid_snapshots import plot_grid_snapshots
from stats_table import write_stats_table

# Heatmap of a chosen statistic over the full alpha/beta grid, at the
# sweep's last recorded step. mode is one of: 'cooperate-strategy',
# 'last-played-cooperate', 'snowdrift-perspective'
plot_statmap('../rust/sweep_output.csv', 'cooperate-strategy', 'statmap.png')

# Panel row showing one configuration's spatial pattern evolving over
# its recorded snapshot steps
plot_grid_snapshots('../rust/snapshot.json', 'snapshot.png')

# Mean / std / 95% confidence interval over a sweep's last N steps, for
# a chosen list of configurations (must be points that were actually
# swept -- this doesn't need a complete grid like plot_statmap does)
write_stats_table('../rust/sweep_output.csv', [(0.5, 0.5), (0.0, 0.0)],
                   'stats.csv', n=50)
"
```

`python/sweep.py` implements the identical sweep driver in pure Python
(also inlined into the notebook, `notebook/sd_pd_pragmatic.ipynb`) —
useful for smaller-scale runs, cross-checking against the Rust output, or
working entirely inside the notebook without touching Rust at all. It's
substantially slower than the Rust binary (see the implementation
comparison in the project's local notes), so it's best suited to smaller
grids/replicate counts than the numbers above.

## License

MIT — see [LICENSE](LICENSE).
