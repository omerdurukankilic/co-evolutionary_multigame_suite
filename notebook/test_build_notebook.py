import nbformat

from build_notebook import build


def test_build_produces_notebook_with_class_and_run_cells(tmp_path):
    out_path = tmp_path / "out.ipynb"
    build(output_path=str(out_path))
    nb = nbformat.read(str(out_path), as_version=4)
    sources = [c["source"] for c in nb["cells"]]
    assert any("class SD_PD_Simulation" in s for s in sources)
    assert any("keyed_draw_float" in s for s in sources)
    assert any("width = 3" in s and "length = 3" in s for s in sources)


def test_build_class_cell_matches_tested_source_exactly(tmp_path):
    out_path = tmp_path / "out.ipynb"
    build(output_path=str(out_path))
    nb = nbformat.read(str(out_path), as_version=4)

    with open("sd_pd_simulation.py") as f:
        expected_class_source = f.read()
    with open("rng.py") as f:
        expected_rng_source = f.read()

    class_cells = [c["source"] for c in nb["cells"] if "class SD_PD_Simulation" in c["source"]]
    assert len(class_cells) == 1
    combined_cell = class_cells[0]
    assert expected_rng_source.strip() in combined_cell
    # sd_pd_simulation.py's own `from rng import ...` line is dropped when
    # inlining, since both live in the same cell at that point.
    inlined_class_source = expected_class_source.replace("from rng import keyed_draw_float\n", "")
    assert inlined_class_source.strip() in combined_cell


def test_build_sweep_source_cell_matches_tested_source_exactly(tmp_path):
    out_path = tmp_path / "out.ipynb"
    build(output_path=str(out_path))
    nb = nbformat.read(str(out_path), as_version=4)

    with open("../python/sweep.py") as f:
        expected_sweep_source = f.read()

    sweep_cells = [c["source"] for c in nb["cells"] if c["id"] == "sweep-source-cell"]
    assert len(sweep_cells) == 1
    assert sweep_cells[0] == expected_sweep_source
