import json

from generate_golden import ALL_CASES, generate


def test_generate_produces_all_six_fixture_files(tmp_path):
    generate(output_dir=str(tmp_path))
    produced = sorted(p.name for p in tmp_path.glob("*.json"))
    expected = sorted(f"{name}.json" for name in ALL_CASES)
    assert produced == expected


def test_generated_fixtures_match_committed_golden_files(tmp_path):
    generate(output_dir=str(tmp_path))
    for name in ALL_CASES:
        with open(f"golden/{name}.json") as f:
            committed = json.load(f)
        with open(tmp_path / f"{name}.json") as f:
            regenerated = json.load(f)
        assert committed == regenerated, f"{name} drifted from a fresh oracle run"
