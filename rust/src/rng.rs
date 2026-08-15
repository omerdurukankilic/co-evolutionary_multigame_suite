//! Counter-based RNG: every draw is a pure function of (seed, key_parts),
//! with no dependency on call order. This is the Rust port of
//! python/rng.py's (and notebook/rng.py's) splitmix64-based generator --
//! same algorithm, same golden vectors, independently validated here.
//! Rust's u64 arithmetic wraps on overflow only via the explicit
//! `wrapping_*` methods used below -- plain `+`/`*` would panic on
//! overflow in debug builds, unlike Python's arbitrary-precision ints
//! (which the Python port masks manually after every operation).

const MUL1: u64 = 0xBF58476D1CE4E5B9;
const MUL2: u64 = 0x94D049BB133111EB;

pub fn splitmix64_mix(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(MUL1);
    let z = (z ^ (z >> 27)).wrapping_mul(MUL2);
    z ^ (z >> 31)
}

pub fn keyed_draw_u64(seed: u64, key_parts: &[u64]) -> u64 {
    let mut z = seed;
    for &part in key_parts {
        z = splitmix64_mix(z.wrapping_add(part));
    }
    z
}

pub fn keyed_draw_float(seed: u64, key_parts: &[u64]) -> f64 {
    let z = keyed_draw_u64(seed, key_parts);
    (z >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_mix_known_vectors() {
        assert_eq!(splitmix64_mix(0x9E3779B97F4A7C15), 0xE220A8397B1DCDAF);
    }

    #[test]
    fn splitmix64_mix_zero_is_fixed_point() {
        assert_eq!(splitmix64_mix(0), 0);
    }

    #[test]
    fn keyed_draw_u64_golden_vectors() {
        assert_eq!(keyed_draw_u64(42, &[0, 0, 0]), 14786150710489903454);
        assert_eq!(keyed_draw_u64(42, &[0, 0, 1]), 4781987311292562029);
        assert_eq!(keyed_draw_u64(42, &[1, 5, 0]), 6638527553523812742);
        assert_eq!(keyed_draw_u64(0, &[0, 0, 0]), 0);
        assert_eq!(keyed_draw_u64(7, &[3, 8, 2]), 13097112934573581418);
    }

    #[test]
    fn keyed_draw_u64_is_order_independent_of_call_history() {
        let a = keyed_draw_u64(42, &[1, 5, 0]);
        keyed_draw_u64(1, &[2, 3]);
        let b = keyed_draw_u64(42, &[1, 5, 0]);
        assert_eq!(a, b);
    }

    #[test]
    fn keyed_draw_float_in_unit_interval() {
        for seed in 0..5u64 {
            let f = keyed_draw_float(seed, &[0, 0, 0]);
            assert!((0.0..1.0).contains(&f));
        }
    }

    #[test]
    fn keyed_draw_float_golden_vectors() {
        assert!((keyed_draw_float(42, &[0, 0, 0]) - 0.8015588361505619).abs() < 1e-15);
        assert!((keyed_draw_float(42, &[0, 0, 1]) - 0.25923205158507556).abs() < 1e-15);
        assert!((keyed_draw_float(42, &[1, 5, 0]) - 0.3598752997817699).abs() < 1e-15);
        assert_eq!(keyed_draw_float(0, &[0, 0, 0]), 0.0);
        assert!((keyed_draw_float(7, &[3, 8, 2]) - 0.7099959148476338).abs() < 1e-15);
    }

    #[test]
    fn different_keys_give_different_draws() {
        let base = keyed_draw_float(42, &[0, 0, 0]);
        assert_ne!(keyed_draw_float(43, &[0, 0, 0]), base);
        assert_ne!(keyed_draw_float(42, &[1, 0, 0]), base);
        assert_ne!(keyed_draw_float(42, &[0, 1, 0]), base);
        assert_ne!(keyed_draw_float(42, &[0, 0, 1]), base);
    }
}
