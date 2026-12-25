use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

fn run_cli_with_iterations(input_json: &str, iterations: u32) -> serde_json::Value {
    // Both tests in this file run concurrently on cargo's default test
    // threading, and std::process::id() is identical across threads in
    // the same process -- pid alone isn't enough to keep their temp
    // files apart, so an atomic counter disambiguates concurrent calls.
    static CALL_COUNTER: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let call = CALL_COUNTER.fetch_add(1, Ordering::SeqCst);
    let input_path = dir.join(format!("sim_rs_cli_test_input_{pid}_{call}.json"));
    let output_path = dir.join(format!("sim_rs_cli_test_output_{pid}_{call}.json"));
    std::fs::write(&input_path, input_json).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sim-rs"))
        .arg("--input")
        .arg(&input_path)
        .arg("--output")
        .arg(&output_path)
        .arg("--iterations")
        .arg(iterations.to_string())
        .status()
        .expect("failed to run sim-rs binary");
    assert!(status.success());

    let output_text = std::fs::read_to_string(&output_path).unwrap();
    let value = serde_json::from_str(&output_text).unwrap();

    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&output_path);

    value
}

fn run_cli(input_json: &str) -> serde_json::Value {
    run_cli_with_iterations(input_json, 1)
}

#[test]
fn cli_runs_regular_3x3_fixture_end_to_end() {
    let output = run_cli(
        r#"{
            "width": 3, "length": 3,
            "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
            "perspective_mode": 1, "strategy_mode": 1, "seed": 1,
            "initial_perspective": [["SD","SD","SD"],["SD","SD","SD"],["SD","SD","SD"]],
            "initial_strategy": [["D","C","C"],["C","D","D"],["C","D","D"]]
        }"#,
    );
    assert_eq!(output["grid"], serde_json::json!([["D","D","D"],["D","D","D"],["D","D","D"]]));
    assert_eq!(
        output["perspective"],
        serde_json::json!([["SD","SD","SD"],["SD","SD","SD"],["SD","SD","SD"]])
    );
    assert_eq!(output["field4"], serde_json::json!([[16.0,16.0,16.0],[16.0,16.0,16.0],[16.0,16.0,16.0]]));
}

#[test]
fn cli_runs_von_neumann_5x5_fixture_end_to_end() {
    let perspective: Vec<Vec<String>> = (0..5)
        .map(|r: i32| (0..5).map(|c: i32| if (r + c) % 2 == 0 { "PD" } else { "SD" }.to_string()).collect())
        .collect();
    let strategy: Vec<Vec<String>> = (0..5)
        .map(|r: i32| (0..5).map(|c: i32| if (r * 5 + c) % 3 == 0 { "C" } else { "D" }.to_string()).collect())
        .collect();
    let input = serde_json::json!({
        "width": 5, "length": 5,
        "neighbors": [[-1,0],[1,0],[0,-1],[0,1]],
        "perspective_mode": 1, "strategy_mode": 1, "seed": 2,
        "initial_perspective": perspective,
        "initial_strategy": strategy,
    });
    let output = run_cli(&input.to_string());
    let expected_perspective = serde_json::json!([
        ["SD","SD","SD","SD","PD"],
        ["SD","SD","SD","PD","SD"],
        ["SD","SD","SD","SD","SD"],
        ["SD","SD","SD","SD","SD"],
        ["SD","SD","PD","SD","SD"]
    ]);
    assert_eq!(output["perspective"], expected_perspective);
}

#[test]
fn cli_generates_population_from_alpha_beta_with_zero_iterations() {
    // Verified by direct execution before this plan was written (see the
    // plan's header) -- not hand-derived. Same fixture as
    // notebook/test_sd_pd_simulation.py's, python/test_engine.py's, and
    // rust/src/engine.rs's identically-scoped tests.
    let output = run_cli_with_iterations(
        r#"{
            "width": 10, "length": 10,
            "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
            "perspective_mode": 1, "strategy_mode": 1, "seed": 7,
            "alpha": 0.5, "beta": 0.5
        }"#,
        0,
    );

    let expected_perspective = serde_json::json!([
        ["PD","PD","SD","SD","PD","PD","PD","SD","PD","SD"],
        ["SD","PD","SD","PD","SD","PD","SD","SD","PD","SD"],
        ["SD","SD","PD","PD","PD","PD","SD","SD","SD","PD"],
        ["SD","PD","SD","PD","PD","SD","PD","PD","SD","PD"],
        ["SD","SD","SD","SD","PD","SD","PD","PD","PD","PD"],
        ["SD","PD","PD","PD","SD","PD","PD","PD","SD","SD"],
        ["SD","PD","SD","SD","PD","PD","PD","SD","SD","SD"],
        ["SD","SD","PD","SD","SD","PD","PD","PD","PD","PD"],
        ["SD","SD","PD","SD","PD","SD","PD","SD","PD","PD"],
        ["SD","PD","PD","SD","SD","PD","SD","SD","SD","SD"]
    ]);
    let expected_strategy = serde_json::json!([
        ["D","D","D","C","C","D","C","D","C","C"],
        ["C","C","C","D","D","D","D","D","D","C"],
        ["C","D","C","C","D","C","D","C","D","C"],
        ["D","C","C","C","C","C","D","C","C","D"],
        ["C","D","D","D","D","D","D","C","D","D"],
        ["C","C","C","D","C","D","C","C","D","D"],
        ["C","C","C","C","C","D","C","C","C","D"],
        ["D","D","C","C","C","C","C","D","D","C"],
        ["D","D","D","C","D","C","D","C","D","D"],
        ["D","C","D","D","D","C","D","D","C","D"]
    ]);
    assert_eq!(output["perspective"], expected_perspective);
    assert_eq!(output["grid"], expected_strategy);

    // 0 iterations means no games were ever played -- confirms this is
    // genuinely the raw generated population, not a post-iteration one.
    for row in output["field4"].as_array().unwrap() {
        for v in row.as_array().unwrap() {
            assert_eq!(v.as_f64().unwrap(), 0.0);
        }
    }
}

#[test]
fn cli_rejects_input_with_neither_initial_state_nor_alpha_beta() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let input_path = dir.join(format!("sim_rs_cli_reject_test_input_{pid}.json"));
    let output_path = dir.join(format!("sim_rs_cli_reject_test_output_{pid}.json"));
    std::fs::write(
        &input_path,
        r#"{
            "width": 3, "length": 3,
            "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
            "perspective_mode": 1, "strategy_mode": 1, "seed": 1
        }"#,
    )
    .unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sim-rs"))
        .arg("--input")
        .arg(&input_path)
        .arg("--output")
        .arg(&output_path)
        .status()
        .expect("failed to run sim-rs binary");
    assert!(!status.success());

    let _ = std::fs::remove_file(&input_path);
}

#[test]
fn cli_rejects_alpha_out_of_range() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let input_path = dir.join(format!("sim_rs_cli_alpha_range_test_input_{pid}.json"));
    let output_path = dir.join(format!("sim_rs_cli_alpha_range_test_output_{pid}.json"));
    std::fs::write(
        &input_path,
        r#"{
            "width": 4, "length": 4,
            "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
            "perspective_mode": 0, "strategy_mode": 0, "seed": 1,
            "alpha": -0.1, "beta": 0.5
        }"#,
    )
    .unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_sim-rs"))
        .arg("--input")
        .arg(&input_path)
        .arg("--output")
        .arg(&output_path)
        .arg("--iterations")
        .arg("0")
        .status()
        .expect("failed to run sim-rs binary");
    assert!(!status.success());

    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&output_path);
}

/// Runs sim-rs on an input it should refuse, and returns its stderr. Exit
/// code 1 is the CLI's own clean failure; a panic would exit with 101.
fn run_cli_expecting_clean_error(test_name: &str, input_json: &str) -> String {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let input_path = dir.join(format!("sim_rs_cli_{test_name}_input_{pid}.json"));
    let output_path = dir.join(format!("sim_rs_cli_{test_name}_output_{pid}.json"));
    std::fs::write(&input_path, input_json).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_sim-rs"))
        .arg("--input")
        .arg(&input_path)
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("failed to run sim-rs binary");
    let wrote_output = output_path.exists();
    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&output_path);

    assert_eq!(output.status.code(), Some(1));
    assert!(!wrote_output);
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn cli_rejects_unknown_mode() {
    let stderr = run_cli_expecting_clean_error(
        "unknown_mode",
        r#"{
            "width": 4, "length": 4,
            "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
            "perspective_mode": 7, "strategy_mode": 0, "seed": 1,
            "alpha": 0.5, "beta": 0.5
        }"#,
    );
    assert!(stderr.contains("perspective_mode"), "{stderr}");
}

#[test]
fn cli_rejects_initial_grid_of_wrong_size() {
    let stderr = run_cli_expecting_clean_error(
        "wrong_size_grid",
        r#"{
            "width": 3, "length": 3,
            "neighbors": [[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]],
            "perspective_mode": 0, "strategy_mode": 0, "seed": 1,
            "initial_perspective": [["PD"]], "initial_strategy": [["C"]]
        }"#,
    );
    assert!(stderr.contains("invalid initial state"), "{stderr}");
}
