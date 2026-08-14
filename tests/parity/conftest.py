# tests/parity/conftest.py
"""Makes notebook/'s sd_pd_simulation.py and rng.py importable from tests/parity/,
without duplicating them. Phase A's notebook/ is the oracle every fixture in this
suite is generated from and checked against.
"""
import sys
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent.parent / "notebook"
if str(NOTEBOOK_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOK_DIR))
