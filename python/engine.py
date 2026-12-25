"""Generic SD/PD co-evolution engine (Phase C).

Structure-of-arrays state representation and a transient AgentView
accessor for per-agent branchy logic, per
docs/superpowers/specs/2026-08-13-simulation-engine-rewrite-design.md
Section 7. Method-for-method port of notebook/sd_pd_simulation.py's
SD_PD_Simulation -- same method names, same call structure, same RNG
call sites and key parts -- so it is bit-exact against the notebook
oracle for the same seed (see tests/parity/).
"""
import importlib.util as _il
from pathlib import Path as _Path

import numpy as np

# Load this package's own rng.py by explicit file path rather than a bare
# `import rng`. tests/parity/'s combined test session puts both notebook/
# and python/ on sys.path at once, and both directories have a module
# literally named rng.py -- a bare `import rng` would silently resolve to
# whichever one happened to be imported first and get cached under
# sys.modules['rng'], not necessarily this file's own. This guarantees
# engine.py always uses its own rng.py regardless of import order elsewhere.
_rng_spec = _il.spec_from_file_location("_python_engine_rng", _Path(__file__).resolve().parent / "rng.py")
_rng_module = _il.module_from_spec(_rng_spec)
_rng_spec.loader.exec_module(_rng_module)
keyed_draw_float = _rng_module.keyed_draw_float

PERSPECTIVE_PD = 0
PERSPECTIVE_SD = 1
STRATEGY_D = 0
STRATEGY_C = 1

_PERSPECTIVE_NAMES = {PERSPECTIVE_PD: "PD", PERSPECTIVE_SD: "SD"}
_PERSPECTIVE_CODES = {"PD": PERSPECTIVE_PD, "SD": PERSPECTIVE_SD}
_STRATEGY_NAMES = {STRATEGY_D: "D", STRATEGY_C: "C"}
_STRATEGY_CODES = {"D": STRATEGY_D, "C": STRATEGY_C}


def _validate_neighbors(neighbors, width, length):
    """Reject a neighbor offset list that would alias under periodic
    wraparound on a (width, length) grid -- spec Section 5.1 condition (c).
    Also rejects a raw offset list with duplicate entries or a (0, 0)
    self-offset -- condition (b), independent of grid size.
    """
    as_tuples = [tuple(n) for n in neighbors]
    if len(set(as_tuples)) != len(as_tuples):
        raise ValueError(f"neighbors contains duplicate offsets: {neighbors}")
    if (0, 0) in as_tuples:
        raise ValueError("neighbors must not contain a (0, 0) self-offset")

    reduced = [(dx % width, dy % length) for dx, dy in as_tuples]
    if (0, 0) in reduced:
        raise ValueError(
            f"grid too small for neighbors {neighbors}: an offset reduces to "
            f"(0, 0) modulo ({width}, {length})"
        )
    if len(set(reduced)) != len(reduced):
        raise ValueError(
            f"grid too small for neighbors {neighbors}: two offsets alias "
            f"modulo ({width}, {length})"
        )


class AgentView:
    """Transient per-agent accessor over a Simulation's SoA arrays.
    Constructed on demand -- never stored -- for per-agent, branchy logic
    (game play, Fermi perspective update, strategy threshold decision).
    """
    __slots__ = ("sim", "x", "y")

    def __init__(self, sim, x, y):
        self.sim = sim
        self.x = x
        self.y = y

    @property
    def perspective(self):
        return self.sim.perspective[self.x, self.y]

    @perspective.setter
    def perspective(self, value):
        self.sim.perspective[self.x, self.y] = value

    @property
    def strategy(self):
        return self.sim.strategy[self.x, self.y]

    @strategy.setter
    def strategy(self, value):
        self.sim.strategy[self.x, self.y] = value

    @property
    def sd_game_count(self):
        return self.sim.sd_game_count[self.x, self.y]

    @property
    def c_play_count(self):
        return self.sim.c_play_count[self.x, self.y]

    @property
    def total_payoff(self):
        return self.sim.total_payoff[self.x, self.y]


class Simulation:
    def __init__(self, width=40, length=40, alpha=.5, beta=.5, SD_TRPS=(3, 2, 0, 1),
                 neighbors=((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)),
                 ntrain=100, ncross=1, hst=(0,), draw_PD_prob=.5,
                 majority_perspective_threshold=5, perspective_mode=0,
                 stochastic_noise=0.1, strategy_mode=0, seed=0):
        _validate_neighbors(neighbors, width, length)
        for name, mode in (("perspective_mode", perspective_mode), ("strategy_mode", strategy_mode)):
            if mode not in (0, 1):
                raise ValueError(f"{name} must be 0 or 1, got {mode!r}")

        self.width = width
        self.length = length
        self.alpha = alpha
        self.beta = beta
        self.SD_TRPS = list(SD_TRPS)

        self.SD_payoff_matrix = np.array([
            [[SD_TRPS[2], SD_TRPS[2]], [SD_TRPS[0], SD_TRPS[3]]],
            [[SD_TRPS[3], SD_TRPS[0]], [SD_TRPS[1], SD_TRPS[1]]]
        ])

        self.neighbors = [tuple(n) for n in neighbors]
        self.ntrain = ntrain
        self.ncross = ncross
        self.hst = hst
        self.dp = draw_PD_prob
        self.bs = majority_perspective_threshold
        self.pers_mode = perspective_mode
        self.K = stochastic_noise
        self.st_mode = strategy_mode
        self.seed = seed

        self.total_touches = 2 * len(self.neighbors)
        self.min_payoff = self.SD_payoff_matrix.min() * self.total_touches
        self.max_payoff = self.SD_payoff_matrix.max() * self.total_touches

        self.e_payoff_sd = sum(self.SD_TRPS) / 4
        self.e_payoff_pd = 1  # intentionally a bare literal -- see spec Section 2

        self._iteration_count = 0

        self.perspective = np.full((width, length), PERSPECTIVE_SD, dtype=np.int8)
        self.strategy = np.full((width, length), STRATEGY_D, dtype=np.int8)
        self.sd_payoff_avg = np.full((width, length), np.nan, dtype=np.float64)  # running sum during play; becomes a true average only after finalize_iteration_stats()
        self.sd_game_count = np.zeros((width, length), dtype=np.int32)
        self.c_play_count = np.zeros((width, length), dtype=np.int32)
        self.total_payoff = np.zeros((width, length), dtype=np.float64)

    def set_state(self, perspective, strategy):
        """Set initial perspective/strategy from width x length lists of
        'PD'/'SD' and 'C'/'D' strings -- the same shape/schema as the
        parity suite's golden fixtures."""
        for name, grid in (("perspective", perspective), ("strategy", strategy)):
            if len(grid) != self.width or any(len(row) != self.length for row in grid):
                raise ValueError(f"{name} grid must be {self.width} x {self.length} (width x length)")

        for x in range(self.width):
            for y in range(self.length):
                self.perspective[x, y] = _PERSPECTIVE_CODES[perspective[x][y]]
                self.strategy[x, y] = _STRATEGY_CODES[strategy[x][y]]

    def generate_population(self):
        """Randomly assign SD/C status via a keyed, reproducible
        priority-sort selection -- see
        docs/superpowers/specs/2026-08-15-keyed-population-generation.md.
        Two independent selections: exactly floor(alpha*width*length)
        cells become SD (rest stay PD), and separately exactly
        floor(beta*width*length) cells become C (rest stay D)."""
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if not (0.0 <= self.beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {self.beta}")

        sd_count = int(self.width * self.length * self.alpha)
        c_count = int(self.width * self.length * self.beta)
        cells = [(x, y) for x in range(self.width) for y in range(self.length)]

        sd_ranked = sorted(cells, key=lambda xy: (keyed_draw_float(self.seed, 0, xy[0], xy[1], 2), xy))
        sd_cells = set(sd_ranked[:sd_count])

        c_ranked = sorted(cells, key=lambda xy: (keyed_draw_float(self.seed, 0, xy[0], xy[1], 3), xy))
        c_cells = set(c_ranked[:c_count])

        for x, y in cells:
            self.perspective[x, y] = PERSPECTIVE_SD if (x, y) in sd_cells else PERSPECTIVE_PD
            self.strategy[x, y] = STRATEGY_C if (x, y) in c_cells else STRATEGY_D

    def perspective_grid(self):
        return [[_PERSPECTIVE_NAMES[int(self.perspective[x, y])] for y in range(self.length)]
                for x in range(self.width)]

    def strategy_grid(self):
        return [[_STRATEGY_NAMES[int(self.strategy[x, y])] for y in range(self.length)]
                for x in range(self.width)]

    def neighbor_coords(self, x, y):
        for dx, dy in self.neighbors:
            yield (x + dx) % self.width, (y + dy) % self.length

    def reset_iteration_stats(self):
        self.sd_payoff_avg.fill(np.nan)
        self.sd_game_count.fill(0)
        self.c_play_count.fill(0)
        self.total_payoff.fill(0.0)

    @staticmethod
    def PD_game():
        return 1, 1

    def SD_game(self, player_strategy, neighbor_strategy):
        res = self.SD_payoff_matrix[player_strategy, neighbor_strategy]
        return int(res[0]), int(res[1])

    def single_game(self, x_a, y_a, x_n, y_n):
        view_a = AgentView(self, x_a, y_a)
        view_n = AgentView(self, x_n, y_n)
        if view_a.perspective == view_n.perspective:
            chosen_pd = view_a.perspective == PERSPECTIVE_PD
        else:
            draw = keyed_draw_float(self.seed, self._iteration_count, x_a, y_a, x_n, y_n, 0)
            chosen_pd = draw < self.dp

        if chosen_pd:
            payoff_a, payoff_n = self.PD_game()
            is_sd = False
        else:
            payoff_a, payoff_n = self.SD_game(view_a.strategy, view_n.strategy)
            is_sd = True
        return payoff_a, payoff_n, is_sd

    def iter_stat_update(self, x, y, payoff, is_sd):
        if is_sd:
            prior = self.sd_payoff_avg[x, y]
            prior_total = 0.0 if np.isnan(prior) else prior
            # Raw sum accumulation, not yet an average -- finalize_iteration_stats() divides by sd_game_count later
            self.sd_payoff_avg[x, y] = prior_total + payoff
            if AgentView(self, x, y).strategy == STRATEGY_C:
                self.c_play_count[x, y] += 1
            self.sd_game_count[x, y] += 1
        self.total_payoff[x, y] += payoff

    def play_and_update(self, x, y, dx, dy):
        x_n = (x + dx) % self.width
        y_n = (y + dy) % self.length
        payoff_a, payoff_n, is_sd = self.single_game(x, y, x_n, y_n)
        self.iter_stat_update(x, y, payoff_a, is_sd)
        self.iter_stat_update(x_n, y_n, payoff_n, is_sd)

    def single_agent_iteration(self, x, y):
        for dx, dy in self.neighbors:
            self.play_and_update(x, y, dx, dy)

    def finalize_iteration_stats(self):
        # This is where sd_payoff_avg's running sum becomes a true average
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = self.sd_payoff_avg / self.sd_game_count
        self.sd_payoff_avg = np.where(self.sd_game_count > 0, avg, np.nan)

    def c_play_percentage(self):
        return (self.c_play_count / self.total_touches) * 100

    def population_stats(self):
        """(sd_perspective_pct, c_strategy_pct, last_played_c_pct) --
        matches the original's current_stats() semantics. See
        docs/superpowers/specs/2026-08-15-results-plotting-design.md
        Section 1."""
        total = self.width * self.length
        sd_pct = 100.0 * int(np.count_nonzero(self.perspective == PERSPECTIVE_SD)) / total
        c_pct = 100.0 * int(np.count_nonzero(self.strategy == STRATEGY_C)) / total
        last_played_c_pct = float(np.mean(self.c_play_percentage()))
        return (sd_pct, c_pct, last_played_c_pct)

    def agent_perspective_update(self, x, y):
        view = AgentView(self, x, y)
        pd_count = 1 if view.perspective == PERSPECTIVE_PD else 0

        if self.pers_mode == 0:
            for x_n, y_n in self.neighbor_coords(x, y):
                if self.perspective[x_n, y_n] == PERSPECTIVE_PD:
                    pd_count += 1
        elif self.pers_mode == 1:
            for x_n, y_n in self.neighbor_coords(x, y):
                neighbor = AgentView(self, x_n, y_n)
                if view.perspective == neighbor.perspective:
                    if neighbor.perspective == PERSPECTIVE_PD:
                        pd_count += 1
                else:
                    diff = view.total_payoff - neighbor.total_payoff
                    norm_diff = (diff - self.min_payoff) / (self.max_payoff - self.min_payoff)
                    weight = 1 / (1 + np.exp(norm_diff / self.K))
                    draw = keyed_draw_float(self.seed, self._iteration_count, x, y, x_n, y_n, 1)
                    if draw < weight:
                        if neighbor.perspective == PERSPECTIVE_PD:
                            pd_count += 1
                    else:
                        if view.perspective == PERSPECTIVE_PD:
                            pd_count += 1

        return PERSPECTIVE_PD if pd_count >= self.bs else PERSPECTIVE_SD

    def perspective_update(self):
        # Two-phase: compute every cell's new perspective from the current
        # (pre-update) state first, then commit all of them. Merging this
        # into one loop would let later cells see already-updated neighbors
        # via self.perspective, making the result order-dependent.
        new_perspective = np.empty_like(self.perspective)
        for x in range(self.width):
            for y in range(self.length):
                new_perspective[x, y] = self.agent_perspective_update(x, y)
        for x in range(self.width):
            for y in range(self.length):
                AgentView(self, x, y).perspective = int(new_perspective[x, y])

    def strategy_update(self):
        tt = self.total_touches
        for x in range(self.width):
            for y in range(self.length):
                view = AgentView(self, x, y)
                g = float(view.sd_game_count)
                ch = ((self.e_payoff_sd * g) + (self.e_payoff_pd * (tt - g))) / tt
                prev_payoff = float(view.total_payoff) / tt

                if self.st_mode == 0:
                    view.strategy = STRATEGY_C if prev_payoff < ch else STRATEGY_D
                elif self.st_mode == 1:
                    if prev_payoff < ch:
                        view.strategy = STRATEGY_D if view.strategy == STRATEGY_C else STRATEGY_C

    def iteration(self):
        self._iteration_count += 1
        self.reset_iteration_stats()
        for x in range(self.width):
            for y in range(self.length):
                self.single_agent_iteration(x, y)
        self.finalize_iteration_stats()
        self.perspective_update()
        self.strategy_update()
