//! sim-rs: standalone CLI for Phase D's Rust engine. Reads a JSON file
//! (--input) in the same shape as a tests/parity fixture's "input" block,
//! runs one iteration, and writes a JSON file (--output) in the same
//! shape as that fixture's "expected" block.

use clap::Parser;
use serde::{Deserialize, Serialize};
use std::fs;

use sim_rs::engine::Simulation;

#[derive(Parser)]
#[command(name = "sim-rs")]
struct Args {
    #[arg(long)]
    input: String,
    #[arg(long)]
    output: String,
}

#[derive(Deserialize)]
struct InputSpec {
    width: usize,
    length: usize,
    neighbors: Vec<(i64, i64)>,
    perspective_mode: u8,
    strategy_mode: u8,
    seed: u64,
    initial_perspective: Vec<Vec<String>>,
    initial_strategy: Vec<Vec<String>>,
}

#[derive(Serialize)]
struct OutputResult {
    grid: Vec<Vec<String>>,
    perspective: Vec<Vec<String>>,
    field4: Vec<Vec<f64>>,
    field3_after_avg: Vec<Vec<Option<f64>>>,
}

fn main() {
    let args = Args::parse();

    let input_text = fs::read_to_string(&args.input)
        .unwrap_or_else(|e| panic!("failed to read --input file {:?}: {e}", args.input));
    let input: InputSpec = serde_json::from_str(&input_text)
        .unwrap_or_else(|e| panic!("failed to parse --input JSON: {e}"));

    let mut sim = Simulation::new(
        input.width,
        input.length,
        input.neighbors,
        input.perspective_mode,
        input.strategy_mode,
        input.seed,
    )
    .unwrap_or_else(|e| panic!("invalid simulation configuration: {e}"));

    sim.set_state(&input.initial_perspective, &input.initial_strategy)
        .unwrap_or_else(|e| panic!("invalid initial state: {e}"));
    sim.iteration();

    let result = OutputResult {
        grid: sim.strategy_grid(),
        perspective: sim.perspective_grid(),
        field4: sim.sd_game_count_grid(),
        field3_after_avg: sim.sd_payoff_avg_grid(),
    };

    let output_text = serde_json::to_string_pretty(&result)
        .unwrap_or_else(|e| panic!("failed to serialize output: {e}"));
    fs::write(&args.output, output_text)
        .unwrap_or_else(|e| panic!("failed to write --output file {:?}: {e}", args.output));
}
