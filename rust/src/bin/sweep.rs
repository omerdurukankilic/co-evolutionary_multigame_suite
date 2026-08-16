//! sweep: runs a cross-validated sweep over (alpha, beta) points,
//! writing per-iteration aggregated population stats to a tidy CSV, and
//! optionally full grid snapshots for specific configs to JSON. See
//! docs/superpowers/specs/2026-08-15-results-plotting-design.md.

use clap::Parser;
use serde::Deserialize;
use std::fs;
use std::io::Write;

use sim_rs::engine::Simulation;

#[derive(Parser)]
#[command(name = "sweep")]
struct Args {
    #[arg(long)]
    config: String,
}

#[derive(Deserialize)]
struct SweepConfig {
    width: usize,
    length: usize,
    neighbors: Vec<(i64, i64)>,
    perspective_mode: u8,
    strategy_mode: u8,
    ntrain: u32,
    ncross: u32,
    seed_base: u64,
    points: Vec<(f64, f64)>,
    output_csv: String,
    #[serde(default)]
    snapshots: Vec<SnapshotSpec>,
}

#[derive(Deserialize)]
struct SnapshotSpec {
    alpha: f64,
    beta: f64,
    seed: u64,
    steps: Vec<u32>,
    output_json: String,
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

fn run_point(config: &SweepConfig, alpha: f64, beta: f64) -> Vec<[f64; 3]> {
    let mut sums = vec![[0.0f64; 3]; (config.ntrain + 1) as usize];
    for cross_index in 0..config.ncross {
        let mut sim = Simulation::new(
            config.width,
            config.length,
            config.neighbors.clone(),
            config.perspective_mode,
            config.strategy_mode,
            config.seed_base + cross_index as u64,
        )
        .unwrap_or_else(|e| die(format!("invalid simulation configuration: {e}")));
        sim.generate_population(alpha, beta)
            .unwrap_or_else(|e| die(format!("invalid population parameters: {e}")));

        let stats = sim.population_stats();
        sums[0][0] += stats.0;
        sums[0][1] += stats.1;
        sums[0][2] += stats.2;
        for i in 1..=config.ntrain {
            sim.iteration();
            let stats = sim.population_stats();
            sums[i as usize][0] += stats.0;
            sums[i as usize][1] += stats.1;
            sums[i as usize][2] += stats.2;
        }
    }
    sums.into_iter()
        .map(|s| {
            [
                s[0] / config.ncross as f64,
                s[1] / config.ncross as f64,
                s[2] / config.ncross as f64,
            ]
        })
        .collect()
}

fn write_snapshot(spec: &SnapshotSpec, config: &SweepConfig) {
    let mut sim = Simulation::new(
        config.width,
        config.length,
        config.neighbors.clone(),
        config.perspective_mode,
        config.strategy_mode,
        spec.seed,
    )
    .unwrap_or_else(|e| die(format!("invalid simulation configuration: {e}")));
    sim.generate_population(spec.alpha, spec.beta)
        .unwrap_or_else(|e| die(format!("invalid population parameters: {e}")));

    let mut steps_out: Vec<serde_json::Value> = Vec::new();
    if spec.steps.contains(&0) {
        steps_out.push(serde_json::json!({
            "step": 0, "perspective": sim.perspective_grid(), "strategy": sim.strategy_grid(),
        }));
    }
    for i in 1..=config.ntrain {
        sim.iteration();
        if spec.steps.contains(&i) {
            steps_out.push(serde_json::json!({
                "step": i, "perspective": sim.perspective_grid(), "strategy": sim.strategy_grid(),
            }));
        }
    }

    let out = serde_json::json!({
        "alpha": spec.alpha, "beta": spec.beta, "width": config.width, "length": config.length,
        "ntrain": config.ntrain, "seed": spec.seed, "steps": steps_out,
    });
    let text = serde_json::to_string_pretty(&out)
        .unwrap_or_else(|e| die(format!("failed to serialize snapshot output: {e}")));
    fs::write(&spec.output_json, text)
        .unwrap_or_else(|e| die(format!("failed to write snapshot output {:?}: {e}", spec.output_json)));
}

fn main() {
    let args = Args::parse();
    let config_text = fs::read_to_string(&args.config)
        .unwrap_or_else(|e| die(format!("failed to read --config file {:?}: {e}", args.config)));
    let config: SweepConfig = serde_json::from_str(&config_text)
        .unwrap_or_else(|e| die(format!("failed to parse --config JSON: {e}")));

    if config.ncross == 0 {
        die("ncross must be at least 1");
    }

    let mut csv_out = fs::File::create(&config.output_csv)
        .unwrap_or_else(|e| die(format!("failed to create --output_csv file {:?}: {e}", config.output_csv)));
    writeln!(csv_out, "alpha,beta,iteration,sd_perspective_pct,c_strategy_pct,last_played_c_pct")
        .unwrap_or_else(|e| die(format!("failed to write CSV header: {e}")));

    for &(alpha, beta) in &config.points {
        let means = run_point(&config, alpha, beta);
        for (i, m) in means.iter().enumerate() {
            writeln!(csv_out, "{alpha},{beta},{i},{},{},{}", m[0], m[1], m[2])
                .unwrap_or_else(|e| die(format!("failed to write CSV row: {e}")));
        }
    }

    for spec in &config.snapshots {
        write_snapshot(spec, &config);
    }
}
