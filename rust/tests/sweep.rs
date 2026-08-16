use std::process::Command;

fn temp_paths(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    (
        dir.join(format!("sweep_test_{name}_config_{pid}.json")),
        dir.join(format!("sweep_test_{name}_output_{pid}.csv")),
    )
}

#[test]
fn sweep_writes_expected_header_and_row_count() {
    let (config_path, csv_path) = temp_paths("basic");
    let config = serde_json::json!({
        "width": 3, "length": 3,
        "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
        "perspective_mode": 1, "strategy_mode": 1,
        "ntrain": 2, "ncross": 2, "seed_base": 1,
        "points": [[0.5, 0.5], [1.0, 0.0]],
        "output_csv": csv_path.to_str().unwrap(),
    });
    std::fs::write(&config_path, config.to_string()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sweep"))
        .arg("--config")
        .arg(&config_path)
        .status()
        .expect("failed to run sweep binary");
    assert!(status.success());

    let csv_text = std::fs::read_to_string(&csv_path).unwrap();
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines[0], "alpha,beta,iteration,sd_perspective_pct,c_strategy_pct,last_played_c_pct");
    assert_eq!(lines.len(), 1 + 6); // 2 points x (ntrain+1)=3 rows each

    let _ = std::fs::remove_file(&config_path);
    let _ = std::fs::remove_file(&csv_path);
}

#[test]
fn sweep_ncross_1_ntrain_0_matches_direct_population_stats() {
    let (config_path, csv_path) = temp_paths("direct");
    let neighbors = vec![(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
    let config = serde_json::json!({
        "width": 3, "length": 3,
        "neighbors": neighbors,
        "perspective_mode": 1, "strategy_mode": 1,
        "ntrain": 0, "ncross": 1, "seed_base": 7,
        "points": [[0.5, 0.5]],
        "output_csv": csv_path.to_str().unwrap(),
    });
    std::fs::write(&config_path, config.to_string()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sweep"))
        .arg("--config")
        .arg(&config_path)
        .status()
        .expect("failed to run sweep binary");
    assert!(status.success());

    let mut direct = sim_rs::engine::Simulation::new(3, 3, neighbors, 1, 1, 7).unwrap();
    direct.generate_population(0.5, 0.5).unwrap();
    let expected = direct.population_stats();

    let csv_text = std::fs::read_to_string(&csv_path).unwrap();
    let data_line = csv_text.lines().nth(1).unwrap();
    let fields: Vec<&str> = data_line.split(',').collect();
    assert_eq!(fields[0].parse::<f64>().unwrap(), 0.5);
    assert_eq!(fields[1].parse::<f64>().unwrap(), 0.5);
    assert_eq!(fields[2].parse::<u32>().unwrap(), 0);
    assert_eq!(fields[3].parse::<f64>().unwrap(), expected.0);
    assert_eq!(fields[4].parse::<f64>().unwrap(), expected.1);
    assert_eq!(fields[5].parse::<f64>().unwrap(), expected.2);

    let _ = std::fs::remove_file(&config_path);
    let _ = std::fs::remove_file(&csv_path);
}

#[test]
fn sweep_writes_requested_snapshot_steps() {
    let (config_path, csv_path) = temp_paths("snapshot");
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let snapshot_path = dir.join(format!("sweep_test_snapshot_output_{pid}.json"));
    let config = serde_json::json!({
        "width": 3, "length": 3,
        "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
        "perspective_mode": 1, "strategy_mode": 1,
        "ntrain": 3, "ncross": 1, "seed_base": 7,
        "points": [[0.5, 0.5]],
        "output_csv": csv_path.to_str().unwrap(),
        "snapshots": [
            {"alpha": 0.5, "beta": 0.5, "seed": 7, "steps": [0, 2, 3],
             "output_json": snapshot_path.to_str().unwrap()}
        ],
    });
    std::fs::write(&config_path, config.to_string()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sweep"))
        .arg("--config")
        .arg(&config_path)
        .status()
        .expect("failed to run sweep binary");
    assert!(status.success());

    let snapshot: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&snapshot_path).unwrap()).unwrap();
    let steps = snapshot["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[0]["step"], 0);
    assert_eq!(steps[1]["step"], 2);
    assert_eq!(steps[2]["step"], 3);

    let _ = std::fs::remove_file(&config_path);
    let _ = std::fs::remove_file(&csv_path);
    let _ = std::fs::remove_file(&snapshot_path);
}

#[test]
fn sweep_rejects_ncross_zero() {
    let (config_path, csv_path) = temp_paths("ncross_zero");
    let config = serde_json::json!({
        "width": 3, "length": 3,
        "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
        "perspective_mode": 1, "strategy_mode": 1,
        "ntrain": 1, "ncross": 0, "seed_base": 1,
        "points": [[0.5, 0.5]],
        "output_csv": csv_path.to_str().unwrap(),
    });
    std::fs::write(&config_path, config.to_string()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sweep"))
        .arg("--config")
        .arg(&config_path)
        .status()
        .expect("failed to run sweep binary");
    assert!(!status.success());

    let _ = std::fs::remove_file(&config_path);
}
