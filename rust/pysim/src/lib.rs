//! PyO3 bindings for Phase D's sim-rs engine.
//!
//! This is a thin wrapper crate, not a reimplementation: all state and
//! logic live in the existing `sim-rs` library crate (`rust/`, depended on
//! here via a plain path dependency), unchanged by this crate's existence.
//! Deferred (not precluded) in the original design specifically so bindings
//! could be added later without redesigning the core -- see
//! docs/superpowers/specs/2026-08-13-simulation-engine-rewrite-design.md
//! Section 3/10.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sim_rs::engine::Simulation as CoreSimulation;

/// Python-visible wrapper around sim-rs's `Simulation`. Same construction
/// arguments, same method names, same semantics as the Rust core and the
/// `python/engine.py`/notebook oracle it's ported from -- see those for the
/// authoritative behavior; this class adds no logic of its own.
#[pyclass]
struct Simulation {
    inner: CoreSimulation,
}

#[pymethods]
impl Simulation {
    #[new]
    fn new(
        width: usize,
        length: usize,
        neighbors: Vec<(i64, i64)>,
        perspective_mode: u8,
        strategy_mode: u8,
        seed: u64,
    ) -> PyResult<Self> {
        CoreSimulation::new(width, length, neighbors, perspective_mode, strategy_mode, seed)
            .map(|inner| Simulation { inner })
            .map_err(PyValueError::new_err)
    }

    fn set_state(&mut self, perspective: Vec<Vec<String>>, strategy: Vec<Vec<String>>) -> PyResult<()> {
        self.inner.set_state(&perspective, &strategy).map_err(PyValueError::new_err)
    }

    fn generate_population(&mut self, alpha: f64, beta: f64) -> PyResult<()> {
        self.inner.generate_population(alpha, beta).map_err(PyValueError::new_err)
    }

    fn iteration(&mut self) {
        self.inner.iteration();
    }

    fn perspective_grid(&self) -> Vec<Vec<String>> {
        self.inner.perspective_grid()
    }

    fn strategy_grid(&self) -> Vec<Vec<String>> {
        self.inner.strategy_grid()
    }

    fn sd_game_count_grid(&self) -> Vec<Vec<f64>> {
        self.inner.sd_game_count_grid()
    }

    fn sd_payoff_avg_grid(&self) -> Vec<Vec<Option<f64>>> {
        self.inner.sd_payoff_avg_grid()
    }

    fn c_play_percentage(&self) -> Vec<f64> {
        self.inner.c_play_percentage()
    }

    fn population_stats(&self) -> (f64, f64, f64) {
        self.inner.population_stats()
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.width
    }

    #[getter]
    fn length(&self) -> usize {
        self.inner.length
    }
}

#[pymodule]
fn pysim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Simulation>()?;
    Ok(())
}
