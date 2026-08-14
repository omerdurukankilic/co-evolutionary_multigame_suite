import json
from pathlib import Path

import pytest

from backends import BACKENDS

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
FIXTURE_PATHS = sorted(GOLDEN_DIR.glob("*.json"))


@pytest.mark.parametrize("fixture_path", FIXTURE_PATHS, ids=lambda p: p.stem)
@pytest.mark.parametrize("backend_name", list(BACKENDS.keys()))
def test_backend_matches_fixture(backend_name, fixture_path):
    backend = BACKENDS[backend_name]
    with open(fixture_path) as f:
        fixture = json.load(f)
    actual = backend.run(fixture["input"])
    assert actual == fixture["expected"]
