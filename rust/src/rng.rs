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
    // Scramble the seed before any key part is added. Adding the raw seed to
    // the first part (the iteration) would make consecutive seeds share
    // streams: seed 1 at iteration 2 would equal seed 2 at iteration 1.
    let mut z = splitmix64_mix(seed);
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
        assert_eq!(keyed_draw_u64(42, &[0, 0, 0]), 17399711335749928852);
        assert_eq!(keyed_draw_u64(42, &[0, 0, 1]), 16039620435136425395);
        assert_eq!(keyed_draw_u64(42, &[1, 5, 0]), 8001104270198610877);
        assert_eq!(keyed_draw_u64(0, &[0, 0, 0]), 0);
        assert_eq!(keyed_draw_u64(7, &[3, 8, 2]), 63000387553198555);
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
        assert!((keyed_draw_float(42, &[0, 0, 0]) - 0.9432402415420365).abs() < 1e-15);
        assert!((keyed_draw_float(42, &[0, 0, 1]) - 0.8695095660808901).abs() < 1e-15);
        assert!((keyed_draw_float(42, &[1, 5, 0]) - 0.43374073160161897).abs() < 1e-15);
        assert_eq!(keyed_draw_float(0, &[0, 0, 0]), 0.0);
        assert!((keyed_draw_float(7, &[3, 8, 2]) - 0.0034152578526303046).abs() < 1e-15);
    }

    #[test]
    fn different_keys_give_different_draws() {
        let base = keyed_draw_float(42, &[0, 0, 0]);
        assert_ne!(keyed_draw_float(43, &[0, 0, 0]), base);
        assert_ne!(keyed_draw_float(42, &[1, 0, 0]), base);
        assert_ne!(keyed_draw_float(42, &[0, 1, 0]), base);
        assert_ne!(keyed_draw_float(42, &[0, 0, 1]), base);
    }

    #[test]
    fn consecutive_seeds_do_not_share_draws_across_iterations() {
        // Key order is (iteration, x, y, x_n, y_n, purpose). Adding the raw
        // seed to the iteration made (seed=1, iteration=2) and (seed=2,
        // iteration=1) the same stream, so sweep replicates were not
        // independent.
        let mut draws = std::collections::HashSet::new();
        for seed in 0..50u64 {
            for iteration in 0..=200u64 {
                draws.insert(keyed_draw_u64(seed, &[iteration, 3, 4, 3, 5, 0]));
            }
        }
        assert_eq!(draws.len(), 50 * 201);
    }
}
