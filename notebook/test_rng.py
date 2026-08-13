from rng import splitmix64_mix, keyed_draw_u64, keyed_draw_float

MASK64 = 0xFFFFFFFFFFFFFFFF


def test_splitmix64_mix_known_vectors():
    # Cross-checked against the classic splitmix64 sequential generator
    # (state += 0x9E3779B97F4A7C15, then mix(state)), seed=0, first value.
    assert splitmix64_mix(0x9E3779B97F4A7C15) == 0xE220A8397B1DCDAF


def test_splitmix64_mix_zero_is_fixed_point():
    # Known property of this mixer: an all-zero input maps to zero.
    # Not a bug — just means the single all-zero key (seed=0, all key
    # parts=0) produces a degenerate (but still valid, in-range) draw.
    assert splitmix64_mix(0) == 0


def test_splitmix64_mix_stays_in_64_bits():
    assert 0 <= splitmix64_mix(0xFFFFFFFFFFFFFFFF) <= MASK64


def test_keyed_draw_u64_golden_vectors():
    cases = {
        (42, 0, 0, 0): 14786150710489903454,
        (42, 0, 0, 1): 4781987311292562029,
        (42, 1, 5, 0): 6638527553523812742,
        (0, 0, 0, 0): 0,
        (7, 3, 8, 2): 13097112934573581418,
    }
    for (seed, *parts), expected in cases.items():
        assert keyed_draw_u64(seed, *parts) == expected


def test_keyed_draw_u64_is_order_independent_of_call_history():
    # Same key always gives the same result, regardless of what other
    # draws happened before it -- this is the whole point of being
    # counter-based instead of sequentially-advanced.
    a = keyed_draw_u64(42, 1, 5, 0)
    keyed_draw_u64(1, 2, 3)  # unrelated draw in between
    b = keyed_draw_u64(42, 1, 5, 0)
    assert a == b


def test_keyed_draw_float_in_unit_interval():
    for seed in range(5):
        f = keyed_draw_float(seed, 0, 0, 0)
        assert 0.0 <= f < 1.0


def test_keyed_draw_float_golden_vectors():
    cases = {
        (42, 0, 0, 0): 0.8015588361505619,
        (42, 0, 0, 1): 0.25923205158507556,
        (42, 1, 5, 0): 0.3598752997817699,
        (0, 0, 0, 0): 0.0,
        (7, 3, 8, 2): 0.7099959148476338,
    }
    for (seed, *parts), expected in cases.items():
        assert keyed_draw_float(seed, *parts) == expected


def test_different_keys_give_different_draws():
    # Sanity check: changing any single key component changes the output.
    base = keyed_draw_float(42, 0, 0, 0)
    assert keyed_draw_float(43, 0, 0, 0) != base
    assert keyed_draw_float(42, 1, 0, 0) != base
    assert keyed_draw_float(42, 0, 1, 0) != base
    assert keyed_draw_float(42, 0, 0, 1) != base
