# pysim

PyO3 bindings for Phase D's Rust simulation engine (`rust/`), built as a
`maturin`-backed extension module. See `src/lib.rs` for what this crate
wraps and why.

## Building and testing

```sh
cd rust/pysim
uv run maturin develop --release --uv
uv run pytest test_pysim.py -v
```

### Why `pyproject.toml` sets `[tool.uv] package = false`

By default, a `uv run` invocation implicitly runs `uv sync` first, and for a
project whose `pyproject.toml` declares a `[build-system]` (this one uses
`maturin`), `uv sync` treats the project itself as an installable package:
it rebuilds/reinstalls it into `.venv` using its own build/cache metadata.

That reinstall does not know about `maturin develop`'s out-of-band build --
it can silently reinstall a **stale** compiled extension over whatever
`maturin develop --release --uv` most recently built. Symptom: after adding
a new Rust-exposed method and rebuilding with `maturin develop`, a plain
`uv run pytest` fails with `AttributeError: 'builtins.Simulation' object has
no attribute '<new_method>'` even though the Rust code and the last
`maturin develop` build are both correct -- `uv sync` clobbered the install
on the way in.

`package = false` tells uv this project root is not itself an installable
package (`uv.lock` then records it with `source = { virtual = "." }` instead
of `source = { editable = "." }`), so `uv sync` stops trying to
build/install `pysim` and leaves whatever `.venv` state `maturin develop`
left behind alone. With this set, plain `uv run pytest` reliably reflects
the most recent `maturin develop` build -- no `--no-sync` workaround needed.

If you ever remove or change this setting, use
`uv run --no-sync pytest test_pysim.py -v` after `maturin develop` instead,
to skip the sync step that would otherwise reinstall a stale build.
