"""Regenerates every golden fixture in golden/ from Phase A's notebook oracle.
Run this after any change to notebook/sd_pd_simulation.py to confirm the
committed fixtures still match -- do not hand-edit the golden/*.json files.
"""
import json
import os

from oracle import run_case

MOORE_8 = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]
VON_NEUMANN_4 = [[-1, 0], [1, 0], [0, -1], [0, 1]]

_CHECKERBOARD_PERSPECTIVE_3X3 = [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]]
_CHECKERBOARD_STRATEGY_3X3 = [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]

ALL_CASES = {
    # Regular case (spec Section 5) -- also satisfies "a fully-SD-perspective
    # run", since alpha=1 means every cell starts and stays SD. No RNG draws
    # occur on this path (all-same-perspective, so the Fermi/dp branches are
    # never taken) -- a deterministic bit-exact check.
    "regular_3x3_alpha1_fermi_conservative": {
        "input": {
            "width": 3, "length": 3, "neighbors": MOORE_8,
            "perspective_mode": 1, "strategy_mode": 1, "seed": 1,
            "initial_perspective": [["SD", "SD", "SD"], ["SD", "SD", "SD"], ["SD", "SD", "SD"]],
            "initial_strategy": [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]],
        },
        "expected": {
            "grid": [["D", "D", "D"], ["D", "D", "D"], ["D", "D", "D"]],
            "perspective": [["SD", "SD", "SD"], ["SD", "SD", "SD"], ["SD", "SD", "SD"]],
            "field4": [[16.0, 16.0, 16.0], [16.0, 16.0, 16.0], [16.0, 16.0, 16.0]],
            "field3_after_avg": [[1.5, 1.375, 1.375], [1.375, 1.5, 1.5], [1.375, 1.5, 1.5]],
        },
    },
    # "A fully-PD-perspective run" (spec Section 5) -- also deterministic,
    # since PD_game() always returns (1,1) regardless of strategy. Every
    # agent's payoff is exactly break-even against its threshold (both equal
    # 1.0), so no strategy ever flips in conservative mode -- a stable
    # equilibrium, and a second deterministic anchor distinct from the
    # all-SD case above.
    "fully_pd_3x3_fermi_conservative": {
        "input": {
            "width": 3, "length": 3, "neighbors": MOORE_8,
            "perspective_mode": 1, "strategy_mode": 1, "seed": 1,
            "initial_perspective": [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]],
            "initial_strategy": [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]],
        },
        "expected": {
            "grid": [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]],
            "perspective": [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]],
            "field4": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "field3_after_avg": [[None, None, None], [None, None, None], [None, None, None]],
        },
    },
    # Majority-mode half of the "majority-mode vs. Fermi-mode" contrast
    # (spec Section 5). Same starting checkerboard, seed, and strategy_mode
    # as checkerboard_3x3_fermi_conservative_seed7 below -- only
    # perspective_mode differs. field4/field3_after_avg are identical to
    # the Fermi case (game-playing happens before perspective_update() and
    # doesn't depend on perspective_mode). `grid` is therefore identical to
    # the Fermi sibling too (strategy_update() reads only field4/field6, never
    # perspective) -- only `perspective` diverges: majority-mode's simple
    # neighbor-count vote flips every cell to PD here, while Fermi-mode (see
    # the sibling fixture) keeps the checkerboard unchanged for this
    # particular seed.
    "checkerboard_3x3_majority_conservative_seed7": {
        "input": {
            "width": 3, "length": 3, "neighbors": MOORE_8,
            "perspective_mode": 0, "strategy_mode": 1, "seed": 7,
            "initial_perspective": _CHECKERBOARD_PERSPECTIVE_3X3,
            "initial_strategy": _CHECKERBOARD_STRATEGY_3X3,
        },
        "expected": {
            "grid": [["C", "D", "D"], ["D", "C", "D"], ["C", "D", "C"]],
            "perspective": [["PD", "PD", "PD"], ["PD", "PD", "PD"], ["PD", "PD", "PD"]],
            "field4": [[6.0, 9.0, 5.0], [11.0, 3.0, 10.0], [4.0, 16.0, 4.0]],
            "field3_after_avg": [
                [1.0, 1.4444444444444444, 1.4],
                [1.3636363636363635, 1.0, 1.5],
                [1.5, 1.5, 0.75],
            ],
        },
    },
    # Fermi-mode half of the majority-vs-Fermi contrast. Also reused as the
    # baseline for the exploitative-vs-conservative contrast below (same
    # input, only strategy_mode differs between this fixture and the next).
    "checkerboard_3x3_fermi_conservative_seed7": {
        "input": {
            "width": 3, "length": 3, "neighbors": MOORE_8,
            "perspective_mode": 1, "strategy_mode": 1, "seed": 7,
            "initial_perspective": _CHECKERBOARD_PERSPECTIVE_3X3,
            "initial_strategy": _CHECKERBOARD_STRATEGY_3X3,
        },
        "expected": {
            "grid": [["C", "D", "D"], ["D", "C", "D"], ["C", "D", "C"]],
            "perspective": [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]],
            "field4": [[6.0, 9.0, 5.0], [11.0, 3.0, 10.0], [4.0, 16.0, 4.0]],
            "field3_after_avg": [
                [1.0, 1.4444444444444444, 1.4],
                [1.3636363636363635, 1.0, 1.5],
                [1.5, 1.5, 0.75],
            ],
        },
    },
    # Exploitative-mode half of the "exploitative vs. conservative" contrast
    # (spec Section 5) -- same input as checkerboard_3x3_fermi_conservative_seed7
    # above, only strategy_mode differs (0 here vs 1 there). field4 is
    # identical (same games played), and so is `perspective`
    # (perspective_update() never reads strategy_mode) -- only `grid`
    # diverges, because exploitative mode sets strategy directly from the
    # threshold rather than flipping the current one.
    "checkerboard_3x3_fermi_exploitative_seed7": {
        "input": {
            "width": 3, "length": 3, "neighbors": MOORE_8,
            "perspective_mode": 1, "strategy_mode": 0, "seed": 7,
            "initial_perspective": _CHECKERBOARD_PERSPECTIVE_3X3,
            "initial_strategy": _CHECKERBOARD_STRATEGY_3X3,
        },
        "expected": {
            "grid": [["C", "C", "C"], ["C", "C", "D"], ["D", "D", "C"]],
            "perspective": [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]],
            "field4": [[6.0, 9.0, 5.0], [11.0, 3.0, 10.0], [4.0, 16.0, 4.0]],
            "field3_after_avg": [
                [1.0, 1.4444444444444444, 1.4],
                [1.3636363636363635, 1.0, 1.5],
                [1.5, 1.5, 0.75],
            ],
        },
    },
    # "A non-Moore-8 neighbor list" (spec Section 5) -- von Neumann-4 on a
    # 5x5 grid (safely large enough to avoid the aliasing condition in spec
    # Section 5.1). This is the case that would catch total_touches (or
    # field5's percentage) ever being left as a hardcoded 16/8 instead of
    # derived from len(neighbors): total_touches must come out to
    # 2*4=8 here, not 16. The seed is chosen so the resulting `perspective`
    # is not symmetric; a symmetric one could not catch a transposed grid.
    "von_neumann4_5x5_fermi_conservative_seed2": {
        "input": {
            "width": 5, "length": 5, "neighbors": VON_NEUMANN_4,
            "perspective_mode": 1, "strategy_mode": 1, "seed": 2,
            "initial_perspective": [
                ["PD" if (r + c) % 2 == 0 else "SD" for c in range(5)] for r in range(5)
            ],
            "initial_strategy": [
                ["C" if (r * 5 + c) % 3 == 0 else "D" for c in range(5)] for r in range(5)
            ],
        },
        "expected": {
            "grid": [
                ["D", "D", "C", "D", "D"],
                ["D", "D", "D", "C", "D"],
                ["C", "C", "D", "C", "C"],
                ["D", "C", "D", "D", "D"],
                ["D", "D", "D", "D", "D"],
            ],
            "perspective": [
                ["SD", "SD", "SD", "SD", "PD"],
                ["SD", "SD", "SD", "PD", "SD"],
                ["SD", "SD", "SD", "SD", "SD"],
                ["SD", "SD", "SD", "SD", "SD"],
                ["SD", "SD", "PD", "SD", "SD"],
            ],
            "field4": [
                [3.0, 5.0, 3.0, 3.0, 0.0],
                [6.0, 2.0, 4.0, 5.0, 5.0],
                [5.0, 6.0, 4.0, 4.0, 3.0],
                [4.0, 6.0, 4.0, 5.0, 7.0],
                [1.0, 6.0, 2.0, 4.0, 3.0],
            ],
            "field3_after_avg": [
                [1.0, 2.4, 1.0, 1.0, None],
                [2.0, 1.0, 1.5, 1.2, 1.0],
                [0.6, 1.0, 1.0, 0.75, 1.0],
                [1.0, 1.0, 1.5, 1.0, 2.5714285714285716],
                [3.0, 1.0, 3.0, 3.0, 1.0],
            ],
        },
    },
}


def generate(output_dir: str = "golden") -> None:
    os.makedirs(output_dir, exist_ok=True)
    for name, case in ALL_CASES.items():
        actual = run_case(case["input"])
        assert actual == case["expected"], (
            f"oracle output for {name!r} doesn't match the recorded expected value -- "
            f"got {actual!r}"
        )
        with open(os.path.join(output_dir, f"{name}.json"), "w") as f:
            json.dump({"input": case["input"], "expected": case["expected"]}, f, indent=2)


if __name__ == "__main__":
    generate()
