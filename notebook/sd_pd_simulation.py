"""Corrected SD/PD pragmatic co-evolution simulation.

Fixes applied relative to the original sd_pd_pragmatic.ipynb (see
docs/superpowers/specs/2026-08-13-simulation-engine-rewrite-design.md
Section 2):

1. strategy_update()'s `ch` and `prev_payoff` now normalize against
   `total_touches` (2 * len(neighbors)) instead of `len(neighbors)`.
2. __init__'s `min_payoff`/`max_payoff` now scale by `total_touches`
   instead of `len(neighbors)`.
3. `ch`'s `1.5` weight is derived from mean(SD_TRPS) instead of hardcoded.

field5's "/16" (last-played-C%) is likewise derived from `total_touches`
rather than a literal 16, so it stays correct if `neighbors` ever changes.

Separately, `agent_matrix_init()` was subsequently rewritten to be keyed
and seed-reproducible: `seed` now deterministically determines the initial
population (it previously had no effect on agent_matrix_init() at all).
See docs/superpowers/specs/2026-08-15-keyed-population-generation.md.
"""
import numpy as np

from rng import keyed_draw_float


class SD_PD_Simulation:
    def __init__(self, width=40, length=40, alpha=.5, beta=.5, SD_TRPS=(3, 2, 0, 1),
                 neighbors=((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)),
                 ntrain=100, ncross=1, hst=(0,), draw_PD_prob=.5,
                 majority_perspective_threshold=5, perspective_mode=0,
                 stochastic_noise=0.1, strategy_mode=0, print_output=0, seed=0):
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

        self.neighbors = [list(n) for n in neighbors]
        self.ntrain = ntrain
        self.ncross = ncross
        self.hst = hst
        self.dp = draw_PD_prob
        self.bs = majority_perspective_threshold
        self.pers_mode = perspective_mode
        self.K = stochastic_noise
        self.st_mode = strategy_mode
        self.output = print_output
        self.seed = seed

        # FIX 1/2 groundwork: total_touches is the real per-agent touch count
        # (each agent both initiates against, and is visited by, each of its
        # neighbors once per iteration), derived at construction time so it
        # can never drift out of sync with the configured neighbor list.
        self.total_touches = 2 * len(self.neighbors)
        self.min_payoff = self.SD_payoff_matrix.min() * self.total_touches
        self.max_payoff = self.SD_payoff_matrix.max() * self.total_touches

        # FIX 3: derive the SD expected-payoff weight instead of hardcoding 1.5.
        self.e_payoff_sd = sum(self.SD_TRPS) / 4
        self.e_payoff_pd = 1  # intentionally left as a bare literal -- see spec Section 2

        self._iteration_count = 0

    def agent_matrix_init(self):
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if not (0.0 <= self.beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {self.beta}")

        # Keyed, reproducible population generation -- see
        # docs/superpowers/specs/2026-08-15-keyed-population-generation.md.
        # Two independent priority-ranked selections (not the old
        # rejection-sampling loop): every cell gets a keyed pseudo-random
        # priority, cells are ranked by it, and the lowest-ranked
        # floor(alpha*W*L) become SD / floor(beta*W*L) become C. Ties
        # (practically impossible at 53-bit float precision) broken by
        # (x, y) so the result is fully deterministic regardless.
        self.agent_matrix = []
        for i in range(self.length * self.width):
            self.agent_matrix.append([i, "PD", "D", -1, 0, 0, 0])
        self.agent_matrix = np.reshape(np.array(self.agent_matrix),
                                        (self.width, self.length, 7), order="F")

        sd_count = int(self.length * self.width * self.alpha)
        c_count = int(self.length * self.width * self.beta)
        cells = [(x, y) for x in range(self.width) for y in range(self.length)]

        sd_ranked = sorted(cells, key=lambda xy: (keyed_draw_float(self.seed, 0, xy[0], xy[1], 2), xy))
        for x, y in sd_ranked[:sd_count]:
            self.agent_matrix[x, y, 1] = "SD"

        c_ranked = sorted(cells, key=lambda xy: (keyed_draw_float(self.seed, 0, xy[0], xy[1], 3), xy))
        for x, y in c_ranked[:c_count]:
            self.agent_matrix[x, y, 2] = "C"

    def agent_perspective_update(self, x, y):
        PD_count = 0
        if self.agent_matrix[x, y, 1] == "PD":
            PD_count += 1

        if self.pers_mode == 0:
            for i in self.neighbors:
                x_n = (x + i[0] + self.width) % self.width
                y_n = (y + i[1] + self.length) % self.length
                if self.agent_matrix[x_n, y_n, 1] == "PD":
                    PD_count += 1

        elif self.pers_mode == 1:
            for i in self.neighbors:
                x_n = (x + i[0] + self.width) % self.width
                y_n = (y + i[1] + self.length) % self.length
                if self.agent_matrix[x, y, 1] == self.agent_matrix[x_n, y_n, 1]:
                    if self.agent_matrix[x_n, y_n, 1] == "PD":
                        PD_count += 1
                else:
                    diff = float(self.agent_matrix[x, y, 6]) - float(self.agent_matrix[x_n, y_n, 6])
                    norm_diff = (diff - self.min_payoff) / (self.max_payoff - self.min_payoff)
                    W = 1 / (1 + np.exp(norm_diff / self.K))
                    draw = keyed_draw_float(self.seed, self._iteration_count, x, y, x_n, y_n, 1)
                    if draw < W:
                        if self.agent_matrix[x_n, y_n, 1] == "PD":
                            PD_count += 1
                    else:
                        if self.agent_matrix[x, y, 1] == "PD":
                            PD_count += 1

        return "PD" if PD_count >= self.bs else "SD"

    def perspective_update(self):
        # Build a genuine 2D structure indexed the same way it's read --
        # no reshape needed. (A prior version built a flat list in C order
        # then reshaped with order="F", which silently transposed the
        # result on any width==length grid -- a confirmed bug, fixed here.)
        new_perspectives = [[None] * self.length for _ in range(self.width)]
        for i in range(self.width):
            for j in range(self.length):
                new_perspectives[i][j] = self.agent_perspective_update(i, j)
        for i in range(self.width):
            for j in range(self.length):
                self.agent_matrix[i, j, 1] = new_perspectives[i][j]

    def strategy_update(self):
        for i in range(self.width):
            for j in range(self.length):
                g = float(self.agent_matrix[i, j, 4])
                tt = self.total_touches
                # FIX 1: normalize against total_touches, not len(neighbors).
                ch = ((self.e_payoff_sd * g) + (self.e_payoff_pd * (tt - g))) / tt
                prev_payoff = float(self.agent_matrix[i, j, 6]) / tt

                if self.st_mode == 0:
                    self.agent_matrix[i, j, 2] = "C" if prev_payoff < ch else "D"
                elif self.st_mode == 1:
                    if prev_payoff < ch:
                        self.agent_matrix[i, j, 2] = "D" if self.agent_matrix[i, j, 2] == "C" else "C"

    def payoff_reset(self):
        for i in range(self.width):
            for j in range(self.length):
                self.agent_matrix[i, j, 3] = -1
                self.agent_matrix[i, j, 4] = 0
                self.agent_matrix[i, j, 5] = 0
                self.agent_matrix[i, j, 6] = 0

    @staticmethod
    def PD_game():
        return 1, 1

    def SD_game(self, player_move, neighbor_move):
        p_move = 1 if player_move == "C" else 0
        n_move = 1 if neighbor_move == "C" else 0
        res = self.SD_payoff_matrix[p_move, n_move]
        return res[0], res[1]

    def single_game(self, x_a, y_a, x_n, y_n):
        is_SD = 0
        game_a = self.agent_matrix[x_a, y_a, 1]
        game_n = self.agent_matrix[x_n, y_n, 1]
        if game_a == game_n:
            chosen_game = game_a
        else:
            draw = keyed_draw_float(self.seed, self._iteration_count, x_a, y_a, x_n, y_n, 0)
            chosen_game = "PD" if draw < self.dp else "SD"

        if chosen_game == "PD":
            payoff_a, payoff_n = self.PD_game()
        else:
            is_SD = 1
            payoff_a, payoff_n = self.SD_game(self.agent_matrix[x_a, y_a, 2],
                                               self.agent_matrix[x_n, y_n, 2])
        return payoff_a, payoff_n, is_SD

    def iter_stat_update(self, x, y, payoff, is_SD):
        current_total = float(self.agent_matrix[x, y, 6])
        if is_SD == 1:
            current_payoff = float(self.agent_matrix[x, y, 3])
            current_SD_count = float(self.agent_matrix[x, y, 4])
            current_C_count = float(self.agent_matrix[x, y, 5])
            if self.agent_matrix[x, y, 2] == "C":
                self.agent_matrix[x, y, 5] = current_C_count + 1
            if current_payoff == -1:
                current_payoff = 0
            self.agent_matrix[x, y, 3] = current_payoff + payoff
            self.agent_matrix[x, y, 4] = current_SD_count + 1
        self.agent_matrix[x, y, 6] = current_total + payoff

    def play_and_update(self, x, y, n_x, n_y):
        x_n = (x + n_x + self.width) % self.width
        y_n = (y + n_y + self.length) % self.length
        payoff_a, payoff_n, is_SD = self.single_game(x, y, x_n, y_n)
        self.iter_stat_update(x, y, payoff_a, is_SD)
        self.iter_stat_update(x_n, y_n, payoff_n, is_SD)

    def single_agent_iteration(self, x, y):
        for i in self.neighbors:
            self.play_and_update(x, y, i[0], i[1])

    def iteration(self):
        self._iteration_count += 1
        self.payoff_reset()
        for i in range(self.width):
            for j in range(self.length):
                self.single_agent_iteration(i, j)

        for i in range(self.width):
            for j in range(self.length):
                try:
                    self.agent_matrix[i, j, 3] = float(self.agent_matrix[i, j, 3]) / float(self.agent_matrix[i, j, 4])
                    # field5: derived from total_touches, not a hardcoded 16 -- see
                    # spec Section 2's caveat on this exact line.
                    self.agent_matrix[i, j, 5] = (float(self.agent_matrix[i, j, 5]) / self.total_touches) * 100
                except Exception:
                    continue

        self.perspective_update()
        self.strategy_update()

    def perspective_grid(self):
        return [[str(self.agent_matrix[x, y, 1]) for y in range(self.length)] for x in range(self.width)]

    def strategy_grid(self):
        return [[str(self.agent_matrix[x, y, 2]) for y in range(self.length)] for x in range(self.width)]

    def population_stats(self):
        """(sd_perspective_pct, c_strategy_pct, last_played_c_pct) --
        matches the original's current_stats() semantics. See
        docs/superpowers/specs/2026-08-15-results-plotting-design.md
        Section 1."""
        sd_count = 0
        c_count = 0
        last_c_sum = 0.0
        for i in range(self.width):
            for j in range(self.length):
                if self.agent_matrix[i, j, 1] == "SD":
                    sd_count += 1
                if self.agent_matrix[i, j, 2] == "C":
                    c_count += 1
                last_c_sum += float(self.agent_matrix[i, j, 5])
        total = self.width * self.length
        return (100.0 * sd_count / total, 100.0 * c_count / total, last_c_sum / total)
