//! Generic SD/PD co-evolution engine (Phase D).
//!
//! Flat-indexed, structure-of-arrays state representation, ported from
//! python/engine.py's Simulation class -- same method names, same call
//! structure, same RNG call sites and key parts, so it is bit-exact
//! against the Python engine and the notebook oracle for the same seed.
//!
//! One intentional divergence from Python, per
//! docs/superpowers/specs/2026-08-13-simulation-engine-rewrite-design.md
//! Section 8: Rust's borrow checker won't allow a read-capable "view" and
//! a mutation to coexist, so there is no AgentView-equivalent struct.
//! Per-agent reads go through small `&self` accessor methods that return
//! owned Copy values (no borrow held), and per-agent writes go directly
//! through the backing Vec via its flat index.

use crate::rng::keyed_draw_float;

pub const PERSPECTIVE_PD: u8 = 0;
pub const PERSPECTIVE_SD: u8 = 1;
pub const STRATEGY_D: u8 = 0;
pub const STRATEGY_C: u8 = 1;

// Matches python/engine.py's hardcoded defaults for the notebook
// parameters no fixture varies -- see this plan's Architecture note.
const SD_TRPS: [i64; 4] = [3, 2, 0, 1]; // T, R, P, S
const DRAW_PD_PROB: f64 = 0.5;
const MAJORITY_PERSPECTIVE_THRESHOLD: u32 = 5;
const STOCHASTIC_NOISE: f64 = 0.1;

pub struct Simulation {
    pub width: usize,
    pub length: usize,
    neighbors: Vec<(i64, i64)>,
    perspective_mode: u8,
    strategy_mode: u8,
    seed: u64,
    iteration_count: u64,

    sd_payoff_matrix: [[[i64; 2]; 2]; 2],
    total_touches: u32,
    min_payoff: f64,
    max_payoff: f64,
    e_payoff_sd: f64,
    e_payoff_pd: f64,

    perspective: Vec<u8>,
    strategy: Vec<u8>,
    sd_payoff_avg: Vec<f64>, // running sum during play; becomes a true average only after finalize_iteration_stats()
    sd_game_count: Vec<u32>,
    c_play_count: Vec<u32>,
    total_payoff: Vec<f64>,
}

fn validate_neighbors(neighbors: &[(i64, i64)], width: usize, length: usize) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for &offset in neighbors {
        if !seen.insert(offset) {
            return Err(format!("neighbors contains duplicate offsets: {:?}", neighbors));
        }
    }
    if neighbors.contains(&(0, 0)) {
        return Err("neighbors must not contain a (0, 0) self-offset".to_string());
    }

    let width_i = width as i64;
    let length_i = length as i64;
    let reduced: Vec<(i64, i64)> = neighbors
        .iter()
        .map(|&(dx, dy)| (dx.rem_euclid(width_i), dy.rem_euclid(length_i)))
        .collect();
    if reduced.contains(&(0, 0)) {
        return Err(format!(
            "grid too small for neighbors {:?}: an offset reduces to (0, 0) modulo ({}, {})",
            neighbors, width, length
        ));
    }
    let mut reduced_seen = std::collections::HashSet::new();
    for &r in &reduced {
        if !reduced_seen.insert(r) {
            return Err(format!(
                "grid too small for neighbors {:?}: two offsets alias modulo ({}, {})",
                neighbors, width, length
            ));
        }
    }
    Ok(())
}

fn validate_mode(name: &str, mode: u8) -> Result<(), String> {
    if mode > 1 {
        return Err(format!("{name} must be 0 or 1, got {mode}"));
    }
    Ok(())
}

fn validate_grid_size(name: &str, grid: &[Vec<String>], width: usize, length: usize) -> Result<(), String> {
    if grid.len() != width || grid.iter().any(|row| row.len() != length) {
        return Err(format!("{name} grid must be {width} x {length} (width x length)"));
    }
    Ok(())
}

impl Simulation {
    pub fn new(
        width: usize,
        length: usize,
        neighbors: Vec<(i64, i64)>,
        perspective_mode: u8,
        strategy_mode: u8,
        seed: u64,
    ) -> Result<Self, String> {
        validate_neighbors(&neighbors, width, length)?;
        validate_mode("perspective_mode", perspective_mode)?;
        validate_mode("strategy_mode", strategy_mode)?;

        let sd_payoff_matrix = [
            [[SD_TRPS[2], SD_TRPS[2]], [SD_TRPS[0], SD_TRPS[3]]],
            [[SD_TRPS[3], SD_TRPS[0]], [SD_TRPS[1], SD_TRPS[1]]],
        ];
        let total_touches = (2 * neighbors.len()) as u32;
        // The matrix's entries are exactly the 4 SD_TRPS values (each
        // appearing once or twice), so its min/max equal SD_TRPS's min/max.
        let matrix_min = *SD_TRPS.iter().min().unwrap() as f64;
        let matrix_max = *SD_TRPS.iter().max().unwrap() as f64;
        let min_payoff = matrix_min * total_touches as f64;
        let max_payoff = matrix_max * total_touches as f64;
        let e_payoff_sd = SD_TRPS.iter().sum::<i64>() as f64 / 4.0;
        let e_payoff_pd = 1.0; // intentionally a bare literal -- see spec Section 2

        let n = width * length;
        Ok(Simulation {
            width,
            length,
            neighbors,
            perspective_mode,
            strategy_mode,
            seed,
            iteration_count: 0,
            sd_payoff_matrix,
            total_touches,
            min_payoff,
            max_payoff,
            e_payoff_sd,
            e_payoff_pd,
            perspective: vec![PERSPECTIVE_SD; n],
            strategy: vec![STRATEGY_D; n],
            sd_payoff_avg: vec![f64::NAN; n],
            sd_game_count: vec![0; n],
            c_play_count: vec![0; n],
            total_payoff: vec![0.0; n],
        })
    }

    fn idx(&self, x: usize, y: usize) -> usize {
        x * self.length + y
    }

    pub fn set_state(&mut self, perspective: &[Vec<String>], strategy: &[Vec<String>]) -> Result<(), String> {
        validate_grid_size("perspective", perspective, self.width, self.length)?;
        validate_grid_size("strategy", strategy, self.width, self.length)?;
        for x in 0..self.width {
            for y in 0..self.length {
                let i = self.idx(x, y);
                self.perspective[i] = match perspective[x][y].as_str() {
                    "PD" => PERSPECTIVE_PD,
                    "SD" => PERSPECTIVE_SD,
                    other => return Err(format!("invalid perspective {other:?} at ({x},{y})")),
                };
                self.strategy[i] = match strategy[x][y].as_str() {
                    "D" => STRATEGY_D,
                    "C" => STRATEGY_C,
                    other => return Err(format!("invalid strategy {other:?} at ({x},{y})")),
                };
            }
        }
        Ok(())
    }

    pub fn generate_population(&mut self, alpha: f64, beta: f64) -> Result<(), String> {
        // Keyed, reproducible population generation -- see
        // docs/superpowers/specs/2026-08-15-keyed-population-generation.md.
        // Two independent priority-ranked selections, mirroring
        // python/engine.py's generate_population() and
        // notebook/sd_pd_simulation.py's agent_matrix_init() bit-exact.
        if !(0.0..=1.0).contains(&alpha) {
            return Err(format!("alpha must be in [0, 1], got {alpha}"));
        }
        if !(0.0..=1.0).contains(&beta) {
            return Err(format!("beta must be in [0, 1], got {beta}"));
        }

        let sd_count = ((self.width * self.length) as f64 * alpha) as usize;
        let c_count = ((self.width * self.length) as f64 * beta) as usize;

        let mut sd_ranked: Vec<(f64, usize, usize)> = Vec::with_capacity(self.width * self.length);
        let mut c_ranked: Vec<(f64, usize, usize)> = Vec::with_capacity(self.width * self.length);
        for x in 0..self.width {
            for y in 0..self.length {
                sd_ranked.push((keyed_draw_float(self.seed, &[0, x as u64, y as u64, 2]), x, y));
                c_ranked.push((keyed_draw_float(self.seed, &[0, x as u64, y as u64, 3]), x, y));
            }
        }
        // (f64, usize, usize) tuples compare lexicographically: priority
        // first, then (x, y) as a deterministic tie-break. keyed_draw_float
        // never produces NaN, so partial_cmp's None case is unreachable.
        sd_ranked.sort_by(|a, b| a.partial_cmp(b).unwrap());
        c_ranked.sort_by(|a, b| a.partial_cmp(b).unwrap());

        self.perspective.fill(PERSPECTIVE_PD);
        for &(_, x, y) in sd_ranked.iter().take(sd_count) {
            let i = self.idx(x, y);
            self.perspective[i] = PERSPECTIVE_SD;
        }

        self.strategy.fill(STRATEGY_D);
        for &(_, x, y) in c_ranked.iter().take(c_count) {
            let i = self.idx(x, y);
            self.strategy[i] = STRATEGY_C;
        }

        Ok(())
    }

    pub fn perspective_grid(&self) -> Vec<Vec<String>> {
        (0..self.width)
            .map(|x| {
                (0..self.length)
                    .map(|y| {
                        let v = self.perspective[self.idx(x, y)];
                        (if v == PERSPECTIVE_PD { "PD" } else { "SD" }).to_string()
                    })
                    .collect()
            })
            .collect()
    }

    pub fn strategy_grid(&self) -> Vec<Vec<String>> {
        (0..self.width)
            .map(|x| {
                (0..self.length)
                    .map(|y| {
                        let v = self.strategy[self.idx(x, y)];
                        (if v == STRATEGY_C { "C" } else { "D" }).to_string()
                    })
                    .collect()
            })
            .collect()
    }

    pub fn sd_game_count_grid(&self) -> Vec<Vec<f64>> {
        (0..self.width)
            .map(|x| (0..self.length).map(|y| self.sd_game_count[self.idx(x, y)] as f64).collect())
            .collect()
    }

    pub fn sd_payoff_avg_grid(&self) -> Vec<Vec<Option<f64>>> {
        (0..self.width)
            .map(|x| {
                (0..self.length)
                    .map(|y| {
                        let v = self.sd_payoff_avg[self.idx(x, y)];
                        if v.is_nan() { None } else { Some(v) }
                    })
                    .collect()
            })
            .collect()
    }

    fn neighbor_coords(&self, x: usize, y: usize) -> Vec<(usize, usize)> {
        let width_i = self.width as i64;
        let length_i = self.length as i64;
        self.neighbors
            .iter()
            .map(|&(dx, dy)| {
                (
                    (x as i64 + dx).rem_euclid(width_i) as usize,
                    (y as i64 + dy).rem_euclid(length_i) as usize,
                )
            })
            .collect()
    }

    fn reset_iteration_stats(&mut self) {
        self.sd_payoff_avg.fill(f64::NAN);
        self.sd_game_count.fill(0);
        self.c_play_count.fill(0);
        self.total_payoff.fill(0.0);
    }

    fn pd_game() -> (i64, i64) {
        (1, 1)
    }

    fn sd_game(&self, player_strategy: u8, neighbor_strategy: u8) -> (i64, i64) {
        let res = self.sd_payoff_matrix[player_strategy as usize][neighbor_strategy as usize];
        (res[0], res[1])
    }

    fn single_game(&self, xa: usize, ya: usize, xn: usize, yn: usize) -> (i64, i64, bool) {
        let ia = self.idx(xa, ya);
        let inb = self.idx(xn, yn);
        let persp_a = self.perspective[ia];
        let persp_n = self.perspective[inb];

        let chosen_pd = if persp_a == persp_n {
            persp_a == PERSPECTIVE_PD
        } else {
            let draw = keyed_draw_float(
                self.seed,
                &[self.iteration_count, xa as u64, ya as u64, xn as u64, yn as u64, 0],
            );
            draw < DRAW_PD_PROB
        };

        if chosen_pd {
            let (a, n) = Self::pd_game();
            (a, n, false)
        } else {
            let (a, n) = self.sd_game(self.strategy[ia], self.strategy[inb]);
            (a, n, true)
        }
    }

    fn iter_stat_update(&mut self, x: usize, y: usize, payoff: i64, is_sd: bool) {
        let i = self.idx(x, y);
        if is_sd {
            let prior = self.sd_payoff_avg[i];
            let prior_total = if prior.is_nan() { 0.0 } else { prior };
            // Raw sum accumulation, not yet an average -- finalize_iteration_stats() divides by sd_game_count later
            self.sd_payoff_avg[i] = prior_total + payoff as f64;
            if self.strategy[i] == STRATEGY_C {
                self.c_play_count[i] += 1;
            }
            self.sd_game_count[i] += 1;
        }
        self.total_payoff[i] += payoff as f64;
    }

    fn play_and_update(&mut self, x: usize, y: usize, dx: i64, dy: i64) {
        let width_i = self.width as i64;
        let length_i = self.length as i64;
        let xn = (x as i64 + dx).rem_euclid(width_i) as usize;
        let yn = (y as i64 + dy).rem_euclid(length_i) as usize;
        let (payoff_a, payoff_n, is_sd) = self.single_game(x, y, xn, yn);
        self.iter_stat_update(x, y, payoff_a, is_sd);
        self.iter_stat_update(xn, yn, payoff_n, is_sd);
    }

    fn single_agent_iteration(&mut self, x: usize, y: usize) {
        for i in 0..self.neighbors.len() {
            let (dx, dy) = self.neighbors[i];
            self.play_and_update(x, y, dx, dy);
        }
    }

    fn finalize_iteration_stats(&mut self) {
        // This is where sd_payoff_avg's running sum becomes a true average
        for i in 0..self.sd_payoff_avg.len() {
            if self.sd_game_count[i] > 0 {
                self.sd_payoff_avg[i] /= self.sd_game_count[i] as f64;
            } else {
                self.sd_payoff_avg[i] = f64::NAN;
            }
        }
    }

    pub fn c_play_percentage(&self) -> Vec<f64> {
        self.c_play_count
            .iter()
            .map(|&c| (c as f64 / self.total_touches as f64) * 100.0)
            .collect()
    }

    /// (sd_perspective_pct, c_strategy_pct, last_played_c_pct) -- matches
    /// the original's current_stats() semantics. See
    /// docs/superpowers/specs/2026-08-15-results-plotting-design.md
    /// Section 1.
    pub fn population_stats(&self) -> (f64, f64, f64) {
        let total = (self.width * self.length) as f64;
        let sd_count = self.perspective.iter().filter(|&&v| v == PERSPECTIVE_SD).count() as f64;
        let c_count = self.strategy.iter().filter(|&&v| v == STRATEGY_C).count() as f64;
        let last_played_c_pct = self.c_play_percentage().iter().sum::<f64>() / total;
        (100.0 * sd_count / total, 100.0 * c_count / total, last_played_c_pct)
    }

    fn agent_perspective_update(&self, x: usize, y: usize) -> u8 {
        let i = self.idx(x, y);
        let mut pd_count: u32 = if self.perspective[i] == PERSPECTIVE_PD { 1 } else { 0 };

        if self.perspective_mode == 0 {
            for (xn, yn) in self.neighbor_coords(x, y) {
                if self.perspective[self.idx(xn, yn)] == PERSPECTIVE_PD {
                    pd_count += 1;
                }
            }
        } else if self.perspective_mode == 1 {
            for (xn, yn) in self.neighbor_coords(x, y) {
                let ni = self.idx(xn, yn);
                if self.perspective[i] == self.perspective[ni] {
                    if self.perspective[ni] == PERSPECTIVE_PD {
                        pd_count += 1;
                    }
                } else {
                    let diff = self.total_payoff[i] - self.total_payoff[ni];
                    let norm_diff = (diff - self.min_payoff) / (self.max_payoff - self.min_payoff);
                    let weight = 1.0 / (1.0 + (norm_diff / STOCHASTIC_NOISE).exp());
                    let draw = keyed_draw_float(
                        self.seed,
                        &[self.iteration_count, x as u64, y as u64, xn as u64, yn as u64, 1],
                    );
                    if draw < weight {
                        if self.perspective[ni] == PERSPECTIVE_PD {
                            pd_count += 1;
                        }
                    } else if self.perspective[i] == PERSPECTIVE_PD {
                        pd_count += 1;
                    }
                }
            }
        }

        if pd_count >= MAJORITY_PERSPECTIVE_THRESHOLD { PERSPECTIVE_PD } else { PERSPECTIVE_SD }
    }

    fn perspective_update(&mut self) {
        // Two-phase: compute every cell's new perspective from the current
        // (pre-update) state first, then commit all of them. Merging this
        // into one loop would let later cells see already-updated
        // neighbors, making the result order-dependent.
        let mut new_perspective = vec![0u8; self.width * self.length];
        for x in 0..self.width {
            for y in 0..self.length {
                new_perspective[self.idx(x, y)] = self.agent_perspective_update(x, y);
            }
        }
        self.perspective = new_perspective;
    }

    fn strategy_update(&mut self) {
        let tt = self.total_touches as f64;
        for x in 0..self.width {
            for y in 0..self.length {
                let i = self.idx(x, y);
                let g = self.sd_game_count[i] as f64;
                let ch = (self.e_payoff_sd * g + self.e_payoff_pd * (tt - g)) / tt;
                let prev_payoff = self.total_payoff[i] / tt;

                if self.strategy_mode == 0 {
                    self.strategy[i] = if prev_payoff < ch { STRATEGY_C } else { STRATEGY_D };
                } else if self.strategy_mode == 1 && prev_payoff < ch {
                    self.strategy[i] = if self.strategy[i] == STRATEGY_C { STRATEGY_D } else { STRATEGY_C };
                }
            }
        }
    }

    pub fn iteration(&mut self) {
        self.iteration_count += 1;
        self.reset_iteration_stats();
        for x in 0..self.width {
            for y in 0..self.length {
                self.single_agent_iteration(x, y);
            }
        }
        self.finalize_iteration_stats();
        self.perspective_update();
        self.strategy_update();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOORE_8: [(i64, i64); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
    const VON_NEUMANN_4: [(i64, i64); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    #[test]
    fn test_2x2_grid_with_moore8_neighbors_is_rejected() {
        assert!(Simulation::new(2, 2, MOORE_8.to_vec(), 0, 0, 0).is_err());
    }

    #[test]
    fn test_3x3_grid_with_moore8_neighbors_is_accepted() {
        let sim = Simulation::new(3, 3, MOORE_8.to_vec(), 0, 0, 0).unwrap();
        assert_eq!(sim.total_touches, 16);
    }

    #[test]
    fn test_2x2_grid_with_von_neumann4_neighbors_is_rejected() {
        assert!(Simulation::new(2, 2, VON_NEUMANN_4.to_vec(), 0, 0, 0).is_err());
    }

    #[test]
    fn test_3x3_grid_with_von_neumann4_neighbors_is_accepted() {
        let sim = Simulation::new(3, 3, VON_NEUMANN_4.to_vec(), 0, 0, 0).unwrap();
        assert_eq!(sim.total_touches, 8);
    }

    #[test]
    fn test_duplicate_neighbor_offset_is_rejected() {
        let neighbors = vec![(1, 0), (1, 0), (0, 1), (0, -1)];
        assert!(Simulation::new(5, 5, neighbors, 0, 0, 0).is_err());
    }

    #[test]
    fn test_self_offset_neighbor_is_rejected() {
        let neighbors = vec![(0, 0), (1, 0), (0, 1), (0, -1)];
        assert!(Simulation::new(5, 5, neighbors, 0, 0, 0).is_err());
    }

    #[test]
    fn test_set_state_and_read_back_via_grids() {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 1, 1, 0).unwrap();
        let perspective = vec![
            vec!["PD".to_string(), "SD".to_string(), "PD".to_string()],
            vec!["SD".to_string(), "PD".to_string(), "SD".to_string()],
            vec!["PD".to_string(), "SD".to_string(), "PD".to_string()],
        ];
        let strategy = vec![
            vec!["D".to_string(), "C".to_string(), "C".to_string()],
            vec!["C".to_string(), "D".to_string(), "D".to_string()],
            vec!["C".to_string(), "D".to_string(), "D".to_string()],
        ];
        sim.set_state(&perspective, &strategy).unwrap();
        assert_eq!(sim.perspective_grid(), perspective);
        assert_eq!(sim.strategy_grid(), strategy);
    }

    fn make_3x3_all_sd_simulation() -> Simulation {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 1, 1, 1).unwrap();
        let all_sd = vec![vec!["SD".to_string(); 3]; 3];
        let strategy = vec![
            vec!["D".to_string(), "C".to_string(), "C".to_string()],
            vec!["C".to_string(), "D".to_string(), "D".to_string()],
            vec!["C".to_string(), "D".to_string(), "D".to_string()],
        ];
        sim.set_state(&all_sd, &strategy).unwrap();
        sim
    }

    #[test]
    fn test_pd_game_always_returns_one_one() {
        assert_eq!(Simulation::pd_game(), (1, 1));
    }

    #[test]
    fn test_sd_game_payoff_matrix_lookup() {
        let sim = Simulation::new(3, 3, MOORE_8.to_vec(), 0, 0, 0).unwrap();
        // SD_TRPS = (T=3, R=2, P=0, S=1)
        assert_eq!(sim.sd_game(STRATEGY_D, STRATEGY_D), (0, 0));
        assert_eq!(sim.sd_game(STRATEGY_C, STRATEGY_C), (2, 2));
        assert_eq!(sim.sd_game(STRATEGY_C, STRATEGY_D), (1, 3));
    }

    #[test]
    fn test_single_game_same_perspective_is_deterministic_no_rng() {
        let sim = make_3x3_all_sd_simulation();
        let (payoff_a, payoff_n, is_sd) = sim.single_game(0, 0, 1, 0);
        assert!(is_sd);
        // (0,0) is D, (1,0) is C -> SD_game(D, C) = (T, S) = (3, 1)
        assert_eq!((payoff_a, payoff_n), (3, 1));
    }

    #[test]
    fn test_single_game_dp_draw_uses_keyed_rng() {
        let mut sim = Simulation::new(5, 5, MOORE_8.to_vec(), 1, 1, 123).unwrap();
        let perspective: Vec<Vec<String>> = (0..5)
            .map(|r| (0..5).map(|c| if (r + c) % 2 == 0 { "PD".to_string() } else { "SD".to_string() }).collect())
            .collect();
        let strategy = vec![vec!["D".to_string(); 5]; 5];
        sim.set_state(&perspective, &strategy).unwrap();

        let expected = keyed_draw_float(sim.seed, &[sim.iteration_count, 0, 0, 0, 1, 0]);
        let (payoff_a, payoff_n, is_sd) = sim.single_game(0, 0, 0, 1);
        let chosen_pd = (payoff_a, payoff_n, is_sd) == (1, 1, false);
        assert_eq!(chosen_pd, expected < DRAW_PD_PROB);
    }

    #[test]
    fn test_full_play_pass_matches_regular_fixture_field4() {
        let mut sim = make_3x3_all_sd_simulation();
        sim.reset_iteration_stats();
        for x in 0..3 {
            for y in 0..3 {
                sim.single_agent_iteration(x, y);
            }
        }
        for i in 0..9 {
            assert_eq!(sim.sd_game_count[i], 16);
        }
    }

    #[test]
    fn test_full_play_pass_matches_regular_fixture_field3_after_avg() {
        let mut sim = make_3x3_all_sd_simulation();
        sim.reset_iteration_stats();
        for x in 0..3 {
            for y in 0..3 {
                sim.single_agent_iteration(x, y);
            }
        }
        sim.finalize_iteration_stats();
        let expected = [1.5, 1.375, 1.375, 1.375, 1.5, 1.5, 1.375, 1.5, 1.5];
        for i in 0..9 {
            assert!((sim.sd_payoff_avg[i] - expected[i]).abs() < 1e-9);
        }
    }

    #[test]
    fn test_finalize_iteration_stats_leaves_untouched_cells_as_nan() {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 0, 0, 0).unwrap();
        sim.reset_iteration_stats();
        sim.finalize_iteration_stats();
        assert!(sim.sd_payoff_avg.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn test_c_play_percentage_derived_from_c_play_count() {
        let mut sim = make_3x3_all_sd_simulation();
        sim.reset_iteration_stats();
        for x in 0..3 {
            for y in 0..3 {
                sim.single_agent_iteration(x, y);
            }
        }
        // strategy grid is [[D,C,C],[C,D,D],[C,D,D]]; C-strategy cells hit
        // 16/16 touches, D-strategy cells hit 0/16.
        let expected = [0.0, 100.0, 100.0, 100.0, 0.0, 0.0, 100.0, 0.0, 0.0];
        let pct = sim.c_play_percentage();
        for i in 0..9 {
            assert!((pct[i] - expected[i]).abs() < 1e-9);
        }
    }

    fn checkerboard_perspective() -> Vec<Vec<String>> {
        vec![
            vec!["PD".to_string(), "SD".to_string(), "PD".to_string()],
            vec!["SD".to_string(), "PD".to_string(), "SD".to_string()],
            vec!["PD".to_string(), "SD".to_string(), "PD".to_string()],
        ]
    }

    fn checkerboard_strategy() -> Vec<Vec<String>> {
        vec![
            vec!["D".to_string(), "C".to_string(), "C".to_string()],
            vec!["C".to_string(), "D".to_string(), "D".to_string()],
            vec!["C".to_string(), "D".to_string(), "D".to_string()],
        ]
    }

    fn make_checkerboard_simulation(perspective_mode: u8, seed: u64) -> Simulation {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), perspective_mode, 1, seed).unwrap();
        sim.set_state(&checkerboard_perspective(), &checkerboard_strategy()).unwrap();
        sim
    }

    fn run_play_and_stats(sim: &mut Simulation) {
        sim.iteration_count += 1;
        sim.reset_iteration_stats();
        for x in 0..sim.width {
            for y in 0..sim.length {
                sim.single_agent_iteration(x, y);
            }
        }
        sim.finalize_iteration_stats();
    }

    #[test]
    fn test_majority_mode_perspective_update_matches_fixture() {
        let mut sim = make_checkerboard_simulation(0, 7);
        run_play_and_stats(&mut sim);
        sim.perspective_update();
        let expected = vec![vec!["PD".to_string(); 3]; 3];
        assert_eq!(sim.perspective_grid(), expected);
    }

    #[test]
    fn test_fermi_mode_perspective_update_matches_fixture() {
        let mut sim = make_checkerboard_simulation(1, 7);
        run_play_and_stats(&mut sim);
        sim.perspective_update();
        assert_eq!(sim.perspective_grid(), checkerboard_perspective());
    }

    #[test]
    fn test_perspective_update_reads_pre_update_state_for_every_cell() {
        let mut sim = make_checkerboard_simulation(0, 7);
        run_play_and_stats(&mut sim);
        let before = sim.perspective.clone();
        sim.perspective_update();
        assert_ne!(before, sim.perspective);
    }

    #[test]
    fn test_perspective_update_discriminates_two_phase_vs_single_loop_commit() {
        // test_perspective_update_reads_pre_update_state_for_every_cell
        // (above) uses a checkerboard fixture that's symmetric under the
        // exact reordering an accidental single-loop "simplification" of
        // perspective_update would introduce -- it would still pass even
        // if perspective_update() committed each cell immediately instead
        // of batching all commits after every cell is computed from
        // pre-update state. This fixture is asymmetric by design: on a
        // 5x5 Moore-8 grid (every cell's neighbor set is a genuinely
        // different 8 cells, unlike 3x3 where every cell's neighbor set is
        // "everyone else"), (0,0)'s 8 original neighbors give it exactly
        // pd_count=5 (>= the default MAJORITY_PERSPECTIVE_THRESHOLD=5),
        // flipping SD->PD. (0,1) -- the very next cell in row-major
        // iteration order -- has (0,0) as one of its own 8 neighbors, and
        // its other 7 neighbors are pre-tuned to give it exactly
        // pd_count=4 using (0,0)'s ORIGINAL (SD) value, one short of the
        // threshold, but pd_count=5 (crossing the threshold) if it saw
        // (0,0)'s already-updated (PD) value instead.
        //
        // Verified in Python (python/test_engine.py's identically-named
        // test) by actually running a deliberately-broken single-loop
        // variant against this exact fixture before finalizing these
        // expected values: the buggy version produces perspective[0][1]
        // == "PD", diverging from the correct two-phase result below. The
        // same divergence logic applies here since this is a bit-exact
        // port of the same algorithm -- confirmed by cross-checking this
        // fixture's output through the sim-rs CLI against python/engine.py
        // directly, both producing perspective[0][1] == "SD".
        let mut sim = Simulation::new(5, 5, MOORE_8.to_vec(), 0, 1, 0).unwrap();
        let mut perspective = vec![vec!["SD".to_string(); 5]; 5];
        for &(x, y) in &[(4usize, 0usize), (1, 0), (4, 1), (1, 1), (4, 4)] {
            perspective[x][y] = "PD".to_string();
        }
        let strategy = vec![vec!["D".to_string(); 5]; 5];
        sim.set_state(&perspective, &strategy).unwrap();

        sim.perspective_update();

        let expected = vec![
            vec!["PD", "SD", "SD", "SD", "SD"],
            vec!["SD", "SD", "SD", "SD", "SD"],
            vec!["SD", "SD", "SD", "SD", "SD"],
            vec!["SD", "SD", "SD", "SD", "SD"],
            vec!["SD", "SD", "SD", "SD", "SD"],
        ];
        let expected: Vec<Vec<String>> = expected
            .into_iter()
            .map(|row| row.into_iter().map(String::from).collect())
            .collect();
        assert_eq!(sim.perspective_grid(), expected);
    }

    #[test]
    fn test_full_iteration_matches_regular_fixture() {
        let mut sim = make_3x3_all_sd_simulation();
        sim.iteration();
        assert_eq!(sim.strategy_grid(), vec![vec!["D".to_string(); 3]; 3]);
        assert_eq!(sim.perspective_grid(), vec![vec!["SD".to_string(); 3]; 3]);
    }

    #[test]
    fn test_full_iteration_matches_fully_pd_fixture() {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 1, 1, 1).unwrap();
        let all_pd = vec![vec!["PD".to_string(); 3]; 3];
        let strategy = checkerboard_strategy(); // reuse [[D,C,C],[C,D,D],[C,D,D]]
        sim.set_state(&all_pd, &strategy).unwrap();
        sim.iteration();
        assert_eq!(sim.strategy_grid(), strategy);
        assert_eq!(sim.perspective_grid(), all_pd);
        for i in 0..9 {
            assert_eq!(sim.sd_game_count[i], 0);
            assert!(sim.sd_payoff_avg[i].is_nan());
        }
    }

    #[test]
    fn test_full_iteration_matches_checkerboard_fermi_exploitative_fixture() {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 1, 0, 7).unwrap();
        sim.set_state(&checkerboard_perspective(), &checkerboard_strategy()).unwrap();
        sim.iteration();
        let expected_strategy = vec![
            vec!["C".to_string(), "C".to_string(), "C".to_string()],
            vec!["C".to_string(), "C".to_string(), "D".to_string()],
            vec!["D".to_string(), "D".to_string(), "C".to_string()],
        ];
        let expected_perspective = vec![
            vec!["PD".to_string(), "SD".to_string(), "PD".to_string()],
            vec!["SD".to_string(), "PD".to_string(), "SD".to_string()],
            vec!["PD".to_string(), "SD".to_string(), "PD".to_string()],
        ];
        assert_eq!(sim.strategy_grid(), expected_strategy);
        assert_eq!(sim.perspective_grid(), expected_perspective);
    }

    #[test]
    fn test_full_iteration_matches_von_neumann_5x5_fixture() {
        // Same scenario as tests/parity/golden/von_neumann4_5x5_fermi_conservative_seed2.json
        // -- the fixture that caught the perspective_update transpose bug
        // (spec Section 2's third confirmed bug). Asymmetric strategy grid,
        // so this specifically guards against a transpose regression here too.
        let von_neumann_4: Vec<(i64, i64)> = vec![(-1, 0), (1, 0), (0, -1), (0, 1)];
        let mut sim = Simulation::new(5, 5, von_neumann_4, 1, 1, 2).unwrap();
        let perspective: Vec<Vec<String>> = (0..5)
            .map(|r| (0..5).map(|c| if (r + c) % 2 == 0 { "PD".to_string() } else { "SD".to_string() }).collect())
            .collect();
        let strategy: Vec<Vec<String>> = (0..5)
            .map(|r| (0..5).map(|c| if (r * 5 + c) % 3 == 0 { "C".to_string() } else { "D".to_string() }).collect())
            .collect();
        sim.set_state(&perspective, &strategy).unwrap();
        sim.iteration();

        let expected_grid = vec![
            vec!["D", "D", "C", "D", "D"],
            vec!["D", "D", "D", "C", "D"],
            vec!["C", "C", "D", "C", "C"],
            vec!["D", "C", "D", "D", "D"],
            vec!["D", "D", "D", "D", "D"],
        ];
        let expected_perspective = vec![
            vec!["SD", "SD", "SD", "SD", "PD"],
            vec!["SD", "SD", "SD", "PD", "SD"],
            vec!["SD", "SD", "SD", "SD", "SD"],
            vec!["SD", "SD", "SD", "SD", "SD"],
            vec!["SD", "SD", "PD", "SD", "SD"],
        ];
        let to_strings = |grid: Vec<Vec<&str>>| -> Vec<Vec<String>> {
            grid.into_iter().map(|row| row.into_iter().map(String::from).collect()).collect()
        };
        assert_eq!(sim.strategy_grid(), to_strings(expected_grid));
        assert_eq!(sim.perspective_grid(), to_strings(expected_perspective));
    }

    #[test]
    fn test_conservative_mode_flips_strategy_when_below_threshold() {
        let mut sim = make_3x3_all_sd_simulation();
        let i = sim.idx(0, 0);
        sim.strategy[i] = STRATEGY_D;
        sim.sd_game_count[i] = 16;
        sim.total_payoff[i] = 0.0; // prev_payoff=0 < ch -> flips D to C
        sim.strategy_update();
        assert_eq!(sim.strategy[i], STRATEGY_C);
    }

    #[test]
    fn test_conservative_mode_leaves_strategy_unchanged_at_or_above_threshold() {
        let mut sim = make_3x3_all_sd_simulation();
        let i = sim.idx(0, 0);
        sim.strategy[i] = STRATEGY_C;
        sim.sd_game_count[i] = 16;
        sim.total_payoff[i] = 24.0; // prev_payoff=1.5 == ch -> not < ch, no flip
        sim.strategy_update();
        assert_eq!(sim.strategy[i], STRATEGY_C);
    }

    #[test]
    fn test_exploitative_mode_sets_strategy_directly_from_threshold() {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 0, 0, 0).unwrap();
        let i = sim.idx(0, 0);
        sim.strategy[i] = STRATEGY_C;
        sim.sd_game_count[i] = 16;
        sim.total_payoff[i] = 0.0; // prev_payoff=0 < ch -> C regardless of current strategy
        sim.strategy_update();
        assert_eq!(sim.strategy[i], STRATEGY_C);
    }

    #[test]
    fn test_grid_accessors_match_regular_fixture() {
        let mut sim = make_3x3_all_sd_simulation();
        sim.iteration();
        let field4 = sim.sd_game_count_grid();
        for row in &field4 {
            for &v in row {
                assert_eq!(v, 16.0);
            }
        }
        let field3 = sim.sd_payoff_avg_grid();
        let expected = [[1.5, 1.375, 1.375], [1.375, 1.5, 1.5], [1.375, 1.5, 1.5]];
        for x in 0..3 {
            for y in 0..3 {
                assert!((field3[x][y].unwrap() - expected[x][y]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn test_generate_population_rejects_alpha_out_of_range() {
        let mut sim = Simulation::new(4, 4, MOORE_8.to_vec(), 0, 0, 1).unwrap();
        assert!(sim.generate_population(-0.1, 0.5).is_err());
    }

    #[test]
    fn test_generate_population_rejects_beta_out_of_range() {
        let mut sim = Simulation::new(4, 4, MOORE_8.to_vec(), 0, 0, 1).unwrap();
        assert!(sim.generate_population(0.5, 1.5).is_err());
    }

    #[test]
    fn test_generate_population_alpha_1_beta_0_all_sd_all_d() {
        let mut sim = Simulation::new(4, 4, MOORE_8.to_vec(), 0, 0, 3).unwrap();
        sim.generate_population(1.0, 0.0).unwrap();
        assert!(sim.perspective_grid().iter().flatten().all(|v| v == "SD"));
        assert!(sim.strategy_grid().iter().flatten().all(|v| v == "D"));
    }

    #[test]
    fn test_generate_population_alpha_0_beta_1_all_pd_all_c() {
        let mut sim = Simulation::new(4, 4, MOORE_8.to_vec(), 0, 0, 3).unwrap();
        sim.generate_population(0.0, 1.0).unwrap();
        assert!(sim.perspective_grid().iter().flatten().all(|v| v == "PD"));
        assert!(sim.strategy_grid().iter().flatten().all(|v| v == "C"));
    }

    #[test]
    fn test_generate_population_is_deterministic_for_a_given_seed() {
        let mut sim_a = Simulation::new(6, 6, MOORE_8.to_vec(), 0, 0, 11).unwrap();
        sim_a.generate_population(0.5, 0.5).unwrap();
        let mut sim_b = Simulation::new(6, 6, MOORE_8.to_vec(), 0, 0, 11).unwrap();
        sim_b.generate_population(0.5, 0.5).unwrap();
        assert_eq!(sim_a.perspective_grid(), sim_b.perspective_grid());
        assert_eq!(sim_a.strategy_grid(), sim_b.strategy_grid());
    }

    #[test]
    fn test_generate_population_differs_for_different_seeds() {
        let mut sim_a = Simulation::new(6, 6, MOORE_8.to_vec(), 0, 0, 1).unwrap();
        sim_a.generate_population(0.5, 0.5).unwrap();
        let mut sim_b = Simulation::new(6, 6, MOORE_8.to_vec(), 0, 0, 2).unwrap();
        sim_b.generate_population(0.5, 0.5).unwrap();
        assert!(
            sim_a.perspective_grid() != sim_b.perspective_grid()
                || sim_a.strategy_grid() != sim_b.strategy_grid()
        );
    }

    #[test]
    fn test_generate_population_selects_exact_counts_from_alpha_beta() {
        let mut sim = Simulation::new(10, 10, MOORE_8.to_vec(), 0, 0, 7).unwrap();
        sim.generate_population(0.5, 0.5).unwrap();
        let sd_count = sim.perspective_grid().iter().flatten().filter(|v| *v == "SD").count();
        let c_count = sim.strategy_grid().iter().flatten().filter(|v| *v == "C").count();
        assert_eq!(sd_count, 50);
        assert_eq!(c_count, 50);
    }

    #[test]
    fn test_generate_population_matches_independently_verified_10x10_grid() {
        // Verified by direct execution before this plan was written (see
        // the plan's header) -- not hand-derived. Same fixture as
        // notebook/test_sd_pd_simulation.py's and python/test_engine.py's
        // identically-scoped tests -- all implementations must agree.
        let mut sim = Simulation::new(10, 10, MOORE_8.to_vec(), 0, 0, 7).unwrap();
        sim.generate_population(0.5, 0.5).unwrap();

        let expected_perspective: Vec<Vec<&str>> = vec![
            vec!["PD", "PD", "SD", "SD", "PD", "PD", "PD", "SD", "PD", "SD"],
            vec!["SD", "PD", "SD", "PD", "SD", "PD", "SD", "SD", "PD", "SD"],
            vec!["SD", "SD", "PD", "PD", "PD", "PD", "SD", "SD", "SD", "PD"],
            vec!["SD", "PD", "SD", "PD", "PD", "SD", "PD", "PD", "SD", "PD"],
            vec!["SD", "SD", "SD", "SD", "PD", "SD", "PD", "PD", "PD", "PD"],
            vec!["SD", "PD", "PD", "PD", "SD", "PD", "PD", "PD", "SD", "SD"],
            vec!["SD", "PD", "SD", "SD", "PD", "PD", "PD", "SD", "SD", "SD"],
            vec!["SD", "SD", "PD", "SD", "SD", "PD", "PD", "PD", "PD", "PD"],
            vec!["SD", "SD", "PD", "SD", "PD", "SD", "PD", "SD", "PD", "PD"],
            vec!["SD", "PD", "PD", "SD", "SD", "PD", "SD", "SD", "SD", "SD"],
        ];
        let expected_strategy: Vec<Vec<&str>> = vec![
            vec!["D", "D", "D", "C", "C", "D", "C", "D", "C", "C"],
            vec!["C", "C", "C", "D", "D", "D", "D", "D", "D", "C"],
            vec!["C", "D", "C", "C", "D", "C", "D", "C", "D", "C"],
            vec!["D", "C", "C", "C", "C", "C", "D", "C", "C", "D"],
            vec!["C", "D", "D", "D", "D", "D", "D", "C", "D", "D"],
            vec!["C", "C", "C", "D", "C", "D", "C", "C", "D", "D"],
            vec!["C", "C", "C", "C", "C", "D", "C", "C", "C", "D"],
            vec!["D", "D", "C", "C", "C", "C", "C", "D", "D", "C"],
            vec!["D", "D", "D", "C", "D", "C", "D", "C", "D", "D"],
            vec!["D", "C", "D", "D", "D", "C", "D", "D", "C", "D"],
        ];
        let to_strings = |grid: Vec<Vec<&str>>| -> Vec<Vec<String>> {
            grid.into_iter().map(|row| row.into_iter().map(String::from).collect()).collect()
        };
        assert_eq!(sim.perspective_grid(), to_strings(expected_perspective));
        assert_eq!(sim.strategy_grid(), to_strings(expected_strategy));
    }

    #[test]
    fn test_population_stats_on_hand_set_3x3_grid() {
        let mut sim = Simulation::new(3, 3, MOORE_8.to_vec(), 1, 1, 1).unwrap();
        let perspective = vec![
            vec!["SD".to_string(), "SD".to_string(), "SD".to_string()],
            vec!["PD".to_string(), "PD".to_string(), "PD".to_string()],
            vec!["PD".to_string(), "PD".to_string(), "PD".to_string()],
        ];
        let strategy = vec![
            vec!["C".to_string(), "C".to_string(), "D".to_string()],
            vec!["C".to_string(), "C".to_string(), "D".to_string()],
            vec!["C".to_string(), "C".to_string(), "D".to_string()],
        ];
        sim.set_state(&perspective, &strategy).unwrap();
        sim.c_play_count.fill(8); // /16 total_touches -> 50% every cell
        let (sd_pct, c_pct, last_played_c_pct) = sim.population_stats();
        assert!((sd_pct - 100.0 * 3.0 / 9.0).abs() < 1e-9);
        assert!((c_pct - 100.0 * 6.0 / 9.0).abs() < 1e-9);
        assert_eq!(last_played_c_pct, 50.0);
    }

    #[test]
    fn test_unknown_mode_is_rejected() {
        for (perspective_mode, strategy_mode, name) in [(2, 0, "perspective_mode"), (0, 2, "strategy_mode")] {
            let err = Simulation::new(3, 3, MOORE_8.to_vec(), perspective_mode, strategy_mode, 0)
                .err()
                .expect("unknown mode should be rejected");
            assert!(err.contains(name), "{err}");
        }
    }

    #[test]
    fn test_set_state_rejects_grid_of_wrong_size() {
        let grid = |w: usize, l: usize, v: &str| vec![vec![v.to_string(); l]; w];
        for (w, l) in [(2, 4), (4, 4), (3, 3), (3, 5)] {
            let mut sim = Simulation::new(3, 4, MOORE_8.to_vec(), 0, 0, 0).unwrap();
            let err = sim.set_state(&grid(w, l, "PD"), &grid(3, 4, "C")).unwrap_err();
            assert!(err.contains("perspective"), "{err}");
            let err = sim.set_state(&grid(3, 4, "PD"), &grid(w, l, "C")).unwrap_err();
            assert!(err.contains("strategy"), "{err}");
        }
    }
}
