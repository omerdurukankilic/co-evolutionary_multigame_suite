"""Named backends the parity suite checks fixtures against. `notebook` is real
today (wraps Phase A's oracle). `python` and `rust` are stubs that skip every
case they're asked to run, via pytest.skip, until Phases C and D exist -- at
that point, replace only this file's PythonBackend/RustBackend bodies with a
real implementation; no test code changes.

Interface each backend must implement:
    run(input_spec: dict) -> dict  # same shape as a fixture's "expected" block,
                                     # or calls pytest.skip(...) if unavailable.
"""
import pytest

from oracle import run_case as _run_notebook_case


class NotebookBackend:
    def run(self, input_spec: dict) -> dict:
        return _run_notebook_case(input_spec)


class PythonBackend:
    """Phase C's generic engine. Not implemented yet -- see spec Section 7.

    Expected interface once Phase C exists: a `python/engine.py` module
    exposing a `Simulation` class constructible with the same keyword
    arguments as `notebook.sd_pd_simulation.SD_PD_Simulation`, plus a way to
    set the initial agent state and run one iteration. Phase C's own plan
    should either conform to this or update this backend (and this comment)
    to match whatever interface it actually lands on.
    """
    def run(self, input_spec: dict) -> dict:
        pytest.skip("Phase C's python/ engine does not exist yet")


class RustBackend:
    """Phase D's Rust CLI. Not implemented yet -- see spec Section 8.

    Expected interface once Phase D exists: a `rust/target/release/sim-rs`
    (or similar) binary accepting `--config <path> --seed <n> --out <path>`,
    writing JSON output in this fixture's `expected` shape. Phase D's own
    plan should either conform to this or update this backend (and this
    comment) to match whatever interface it actually lands on.
    """
    def run(self, input_spec: dict) -> dict:
        pytest.skip("Phase D's rust/ binary does not exist yet")


BACKENDS = {
    "notebook": NotebookBackend(),
    "python": PythonBackend(),
    "rust": RustBackend(),
}
