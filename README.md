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

## Running it

Each subdirectory is its own [uv](https://docs.astral.sh/uv/)-managed
Python project (`notebook/`, `python/`, `tests/parity/`, `analysis/`) or
Cargo project (`rust/`). From within any of them:

```bash
# Python-based projects
uv run pytest

# Rust
cargo test
```

To run a parameter sweep and generate figures:

```bash
# Build the Rust sweep binary
cd rust && cargo build --release --bin sweep

# Run a sweep (see rust/src/bin/sweep.rs for the config JSON schema)
./target/release/sweep --config path/to/config.json

# Plot the results
cd ../analysis
uv run python -c "
from statmaps import plot_statmap
plot_statmap('path/to/sweep_output.csv', 'cooperate-strategy', 'output.png')
"
```

`python/sweep.py` implements the identical sweep driver in pure Python
(also inlined into the notebook), for smaller-scale runs or cross-checking
against the Rust output.

## License

MIT — see [LICENSE](LICENSE).
