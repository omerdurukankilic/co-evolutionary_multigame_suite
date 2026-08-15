use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

fn run_cli(input_json: &str) -> serde_json::Value {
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
        .status()
        .expect("failed to run sim-rs binary");
    assert!(status.success());

    let output_text = std::fs::read_to_string(&output_path).unwrap();
    let value = serde_json::from_str(&output_text).unwrap();

    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&output_path);

    value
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
        "perspective_mode": 1, "strategy_mode": 1, "seed": 3,
        "initial_perspective": perspective,
        "initial_strategy": strategy,
    });
    let output = run_cli(&input.to_string());
    let expected_perspective = serde_json::json!([
        ["SD","SD","SD","SD","PD"],
        ["SD","SD","SD","SD","SD"],
        ["SD","SD","SD","SD","SD"],
        ["SD","SD","SD","SD","SD"],
        ["SD","SD","SD","SD","SD"]
    ]);
    assert_eq!(output["perspective"], expected_perspective);
}
