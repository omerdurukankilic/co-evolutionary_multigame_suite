"""Regenerates sd_pd_pragmatic.ipynb's class-definition, run, and sweep-source
cells from the tested rng.py + sd_pd_simulation.py + ../python/sweep.py
source. Run this after any change to any of those files -- do not hand-edit
the notebook's class, run, or sweep-source cells directly.
"""
import nbformat

SOURCE_NOTEBOOK = "sd_pd_pragmatic.ipynb"


def _inlined_class_source() -> str:
    with open("rng.py") as f:
        rng_source = f.read()
    with open("sd_pd_simulation.py") as f:
        class_source = f.read()
    class_source = class_source.replace("from rng import keyed_draw_float\n", "")
    return rng_source.rstrip() + "\n\n\n" + class_source.lstrip()


def _inlined_sweep_source() -> str:
    with open("../python/sweep.py") as f:
        return f.read()


SWEEP_DEMO_SOURCE = '''\
import os
os.makedirs("../data/results", exist_ok=True)

MOORE_8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]

run_sweep(
    simulation_class=SD_PD_Simulation,
    init_population=lambda sim: sim.agent_matrix_init(),
    width=10, length=10, neighbors=MOORE_8,
    points=[(0.5, 0.5), (0.1, 0.2)],
    ntrain=20, ncross=3, seed_base=1,
    perspective_mode=1, strategy_mode=1,
    output_path="../data/results/sweep_notebook_demo.csv",
)
print("wrote ../data/results/sweep_notebook_demo.csv")
'''


SMALL_GRID_RUN_SOURCE = '''\
width = 3
length = 3
alpha = 1.0
beta = 4 / 9
sim = SD_PD_Simulation(width=width, length=length, alpha=alpha, beta=beta,
                        perspective_mode=1, strategy_mode=1, seed=1)

agent_matrix = []
for i in range(width * length):
    agent_matrix.append([i, "SD", "D", -1, 0, 0, 0])
agent_matrix = np.reshape(np.array(agent_matrix), (width, length, 7), order="F")
init = [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]
for r in range(3):
    for c in range(3):
        agent_matrix[r, c, 2] = init[r][c]
sim.agent_matrix = agent_matrix

sim.iteration()

import json
golden = {
    "grid": [[str(sim.agent_matrix[r, c, 2]) for c in range(length)] for r in range(width)],
    "perspective": [[str(sim.agent_matrix[r, c, 1]) for c in range(length)] for r in range(width)],
    "field4": [[float(sim.agent_matrix[r, c, 4]) for c in range(length)] for r in range(width)],
    "field3_after_avg": [[float(sim.agent_matrix[r, c, 3]) if float(sim.agent_matrix[r, c, 4]) > 0 else None
                            for c in range(length)] for r in range(width)],
}
with open("golden/3x3_alpha1_beta4-9.json", "w") as f:
    json.dump(golden, f, indent=2)
print(json.dumps(golden, indent=2))

# Second golden case: mixed initial perspectives (some PD, some SD), so the
# Fermi-mode perspective update and single_game's dp tie-break actually
# trigger -- the first case above never exercises the RNG at all, since
# every cell starts and stays "SD" (verified: 0 keyed_draw_float calls
# during that run). This case, by contrast, makes 80 keyed_draw_float
# calls during its one iteration (40 dp draws + 40 Fermi draws, one per
# cross-perspective neighbor pair -- verified to cover every such pair for
# both draw sites), giving Phase B/C/D something to check cross-language
# RNG-driven behavior against, not just the arithmetic fix.
#
# Note for whoever builds on this next: this specific layout/seed makes
# field4/grid/field3_after_avg robustly seed-sensitive (confirmed: a
# different seed changes them), but the `perspective` output is much
# weaker evidence of Fermi-draw correctness here -- every same-perspective
# neighbor majority already locks a cell's classification regardless of
# any draw outcome, so `perspective` only differs from the input
# checkerboard for a small minority of seeds (empirically ~3% swept over
# seeds 0-499), and seed=7 lands in the "looks unchanged" majority. It's
# still real coverage (a reversed Fermi-branch bug is caught by the other
# fields), just don't treat `perspective` matching as proof of a correct
# Fermi threshold on its own.
sim2 = SD_PD_Simulation(width=width, length=length, perspective_mode=1, strategy_mode=1, seed=7)
agent_matrix2 = []
for i in range(width * length):
    agent_matrix2.append([i, "SD", "D", -1, 0, 0, 0])
agent_matrix2 = np.reshape(np.array(agent_matrix2), (width, length, 7), order="F")
perspectives2 = [["PD", "SD", "PD"], ["SD", "PD", "SD"], ["PD", "SD", "PD"]]
strategies2 = [["D", "C", "C"], ["C", "D", "D"], ["C", "D", "D"]]
for r in range(3):
    for c in range(3):
        agent_matrix2[r, c, 1] = perspectives2[r][c]
        agent_matrix2[r, c, 2] = strategies2[r][c]
sim2.agent_matrix = agent_matrix2

sim2.iteration()

golden2 = {
    "grid": [[str(sim2.agent_matrix[r, c, 2]) for c in range(length)] for r in range(width)],
    "perspective": [[str(sim2.agent_matrix[r, c, 1]) for c in range(length)] for r in range(width)],
    "field4": [[float(sim2.agent_matrix[r, c, 4]) for c in range(length)] for r in range(width)],
    "field3_after_avg": [[float(sim2.agent_matrix[r, c, 3]) if float(sim2.agent_matrix[r, c, 4]) > 0 else None
                            for c in range(length)] for r in range(width)],
}
with open("golden/3x3_mixed_perspective_seed7.json", "w") as f:
    json.dump(golden2, f, indent=2)
print(json.dumps(golden2, indent=2))
'''


def build(output_path: str = SOURCE_NOTEBOOK) -> None:
    nb = nbformat.read(SOURCE_NOTEBOOK, as_version=4)

    class_cell_index = None
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code" and "class SD_PD_Simulation" in cell["source"]:
            class_cell_index = i
            break
    if class_cell_index is None:
        raise RuntimeError("could not find the class-definition cell in the source notebook")

    nb["cells"][class_cell_index]["source"] = _inlined_class_source()
    nb["cells"][class_cell_index]["outputs"] = []
    nb["cells"][class_cell_index]["execution_count"] = None
    nb["cells"][class_cell_index]["id"] = "sd-pd-simulation-class-cell"

    # Drop every cell after the class definition (the original's large
    # parameter sweeps) and replace with a single small-grid run cell.
    # Fixed ids keep re-running this script a no-op diff when the source
    # hasn't changed -- nbformat.v4.new_code_cell() otherwise assigns a
    # fresh random id on every call, which would make every rebuild show a
    # spurious one-line diff even when nothing meaningful changed.
    nb["cells"] = nb["cells"][: class_cell_index + 1]
    run_cell = nbformat.v4.new_code_cell(source=SMALL_GRID_RUN_SOURCE,
                                          id="small-grid-run-cell")
    nb["cells"].append(run_cell)

    sweep_source_cell = nbformat.v4.new_code_cell(source=_inlined_sweep_source(),
                                                    id="sweep-source-cell")
    nb["cells"].append(sweep_source_cell)

    sweep_demo_cell = nbformat.v4.new_code_cell(source=SWEEP_DEMO_SOURCE,
                                                  id="sweep-demo-cell")
    nb["cells"].append(sweep_demo_cell)

    # Cell `id` is only a valid field from nbformat 4.5 (nbformat_minor=5)
    # onward -- the original notebook predates that (nbformat_minor=2),
    # which makes an id-bearing cell schema-invalid (nbformat.validate()
    # raises). Bump the declared version so the two cells this script
    # actually manages (the class cell and the run cell) are valid
    # alongside their pinned ids. The untouched original cells
    # (installs/imports) staying id-less only produces a soft
    # MissingIDFieldWarning today, not a hard error, and matches their
    # pre-existing state from before this script ever touched the file.
    nb["nbformat_minor"] = 5

    nbformat.write(nb, output_path)


if __name__ == "__main__":
    build()
