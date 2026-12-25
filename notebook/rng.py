"""Counter-based RNG: every draw is a pure function of (seed, *key_parts),
with no dependency on call order. This makes the simulation's random draws
reproducible bit-for-bit across languages and immune to reordering from
future refactors or parallelization -- unlike a sequentially-advanced
generator, where changing loop order silently changes every subsequent draw.

Built on the splitmix64 mixing step (Vigna). See the note in
docs/superpowers/plans/2026-08-13-phase-a-notebook-baseline.md Task 2 for why
this was chosen over Threefry2x32.
"""

MASK64 = 0xFFFFFFFFFFFFFFFF
_MUL1 = 0xBF58476D1CE4E5B9
_MUL2 = 0x94D049BB133111EB


def splitmix64_mix(z: int) -> int:
    """The splitmix64 finalizer/mixing step. z must fit in 64 bits."""
    z &= MASK64
    z = ((z ^ (z >> 30)) * _MUL1) & MASK64
    z = ((z ^ (z >> 27)) * _MUL2) & MASK64
    z = z ^ (z >> 31)
    return z & MASK64


def keyed_draw_u64(seed: int, *key_parts: int) -> int:
    """Deterministic 64-bit draw for the given seed and key parts.

    Key parts should uniquely identify the logical draw site, e.g.
    (iteration, x, y, neighbor_x, neighbor_y, purpose_tag). Python ints
    are arbitrary-precision, so every intermediate result is explicitly
    masked to 64 bits to match Rust's u64 wrapping behavior -- omitting
    this mask is the single most likely way this port silently diverges
    from a Rust reimplementation.
    """
    # Scramble the seed before any key part is added. Adding the raw seed to
    # the first part (the iteration) would make consecutive seeds share
    # streams: seed 1 at iteration 2 would equal seed 2 at iteration 1.
    z = splitmix64_mix(seed)
    for part in key_parts:
        z = splitmix64_mix((z + (part & MASK64)) & MASK64)
    return z


def keyed_draw_float(seed: int, *key_parts: int) -> float:
    """Deterministic draw in [0, 1), using the top 53 bits (float64 mantissa
    precision) of the 64-bit draw."""
    z = keyed_draw_u64(seed, *key_parts)
    return (z >> 11) / (1 << 53)
