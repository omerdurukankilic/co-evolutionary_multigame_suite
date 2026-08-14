# tests/parity/conftest.py
"""Makes notebook/'s sd_pd_simulation.py and rng.py, and python/'s
engine.py, importable from tests/parity/, without duplicating them.
Phase A's notebook/ is the oracle every fixture in this suite is
generated from and checked against; Phase C's python/ is one of the
backends checked against it.

Order matters: notebook/ and python/ each have their own rng.py (two
independent, intentionally-duplicated copies -- see
docs/superpowers/plans/2026-08-14-phase-c-python-engine.md's Architecture
note). notebook/sd_pd_simulation.py does a bare `from rng import ...`
with no protection against which same-named module wins, so
NOTEBOOK_DIR must be inserted at sys.path[0] *after* PYTHON_DIR, so it
ends up ahead of it -- otherwise the notebook oracle would silently pick
up python/'s rng.py instead of its own. (python/engine.py doesn't have
this problem: it loads its own rng.py by explicit file path.)
"""
import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parent.parent.parent / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent.parent / "notebook"
if str(NOTEBOOK_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOK_DIR))
