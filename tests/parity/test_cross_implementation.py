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


def test_python_engine_uses_its_own_rng_module_not_notebooks():
    # tests/parity/ puts both notebook/ and python/ on sys.path at once,
    # and both directories have a module literally named rng.py -- a bare
    # `import rng` inside engine.py would risk silently resolving to
    # whichever one was cached first under sys.modules['rng']. engine.py
    # avoids this via an explicit file-path import (see its top-of-file
    # comment); this test pins that it's actually python/'s own copy.
    from engine import _rng_module
    assert Path(_rng_module.__file__).resolve().parent.name == "python"
