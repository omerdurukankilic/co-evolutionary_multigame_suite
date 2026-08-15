//! sim-rs: standalone CLI for Phase D's Rust engine. Reads a JSON file
//! (--input) describing either an explicit starting grid
//! (initial_perspective/initial_strategy, as in a tests/parity fixture's
//! "input" block) or an alpha/beta population to generate, runs
//! --iterations iterations (default 1, matching the original CLI's only
//! behavior), and writes a JSON file (--output) in the same shape as a
//! fixture's "expected" block.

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
    #[arg(long, default_value_t = 1)]
    iterations: u32,
}

#[derive(Deserialize)]
struct InputSpec {
    width: usize,
    length: usize,
    neighbors: Vec<(i64, i64)>,
    perspective_mode: u8,
    strategy_mode: u8,
    seed: u64,
    #[serde(default)]
    initial_perspective: Option<Vec<Vec<String>>>,
    #[serde(default)]
    initial_strategy: Option<Vec<Vec<String>>>,
    #[serde(default)]
    alpha: Option<f64>,
    #[serde(default)]
    beta: Option<f64>,
}

#[derive(Serialize)]
struct OutputResult {
    grid: Vec<Vec<String>>,
    perspective: Vec<Vec<String>>,
    field4: Vec<Vec<f64>>,
    field3_after_avg: Vec<Vec<Option<f64>>>,
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

fn main() {
    let args = Args::parse();

    let input_text = fs::read_to_string(&args.input)
        .unwrap_or_else(|e| die(format!("failed to read --input file {:?}: {e}", args.input)));
    let input: InputSpec = serde_json::from_str(&input_text)
        .unwrap_or_else(|e| die(format!("failed to parse --input JSON: {e}")));

    let mut sim = Simulation::new(
        input.width,
        input.length,
        input.neighbors,
        input.perspective_mode,
        input.strategy_mode,
        input.seed,
    )
    .unwrap_or_else(|e| die(format!("invalid simulation configuration: {e}")));

    match (input.initial_perspective, input.initial_strategy, input.alpha, input.beta) {
        (Some(p), Some(s), None, None) => {
            sim.set_state(&p, &s).unwrap_or_else(|e| die(format!("invalid initial state: {e}")));
        }
        (None, None, Some(alpha), Some(beta)) => {
            sim.generate_population(alpha, beta)
                .unwrap_or_else(|e| die(format!("invalid population parameters: {e}")));
        }
        _ => {
            die(
                "--input must provide either (initial_perspective and initial_strategy) or \
                 (alpha and beta), not a mix or neither",
            );
        }
    }

    for _ in 0..args.iterations {
        sim.iteration();
    }

    let result = OutputResult {
        grid: sim.strategy_grid(),
        perspective: sim.perspective_grid(),
        field4: sim.sd_game_count_grid(),
        field3_after_avg: sim.sd_payoff_avg_grid(),
    };

    let output_text = serde_json::to_string_pretty(&result)
        .unwrap_or_else(|e| die(format!("failed to serialize output: {e}")));
    fs::write(&args.output, output_text)
        .unwrap_or_else(|e| die(format!("failed to write --output file {:?}: {e}", args.output)));
}
