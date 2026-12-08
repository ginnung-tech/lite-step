"""Heat and air moving together: the ``openfoam.air`` adapter (contract ``sim-solver`` 1.13).

The adapter turns the model's voxels into an OpenFOAM case (one region per material, the air one fluid
region, the hot elements held at a temperature), runs it in a pinned Docker image and reads the air's
temperature and velocity and every element's temperature back. Without Docker and the image on this
computer the live test skips, saying so; the rest checks how the case is made and read.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lite_step.tests.test_tools_sim import REPO, runs, scenario  # noqa: F401  (fixtures)
from lite_step.tests.test_tools_sim_fire import HUT
from tools.sim import runner
from tools.sim import model as sim_model
from tools.sim.records import check_result, check_solver

ADAPTER = REPO / "tools" / "sim" / "adapters" / "openfoam.air"


def _solve():
    spec = importlib.util.spec_from_file_location("openfoam_air_solve", ADAPTER / "solve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _openfoam() -> str:
    """Why the live test cannot run here, or "" when Docker and the pinned image are found."""
    docker = shutil.which("docker")
    if not docker:
        return "docker is not on PATH"
    image = _solve().IMAGE
    seen = subprocess.run([docker, "image", "inspect", image], capture_output=True, text=True, check=False)
    return "" if seen.returncode == 0 else f"the image {image} is not pulled (docker pull {image})"


needs_openfoam = pytest.mark.skipif(bool(_openfoam()), reason=_openfoam() or "OpenFOAM found")


def test_the_solver_record_is_valid_and_names_docker():
    doc = json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))
    check_solver(doc)
    assert doc["requires"] == [{"program": "docker", "get": "https://docs.docker.com/get-started/get-docker/"}]
    assert [o["kind"] for o in doc["outputs"]] == ["field", "vectors", "cloud", "events"]


def test_layers_become_one_solid_in_series_and_by_mass():
    solve = _solve()
    # 0.1 m of wood (500 kg/m3, 0.13 W/mK, 1600 J/kgK) on 0.1 m of concrete (2400, 2.0, 880).
    wood = {"name": "wood", "densityKgPerM3": 500, "conductivityWPerMK": 0.13, "specificHeatJPerKgK": 1600, "emissivity": 0.9, "thicknessM": 0.1}
    concrete = {"name": "concrete", "densityKgPerM3": 2400, "conductivityWPerMK": 2.0, "specificHeatJPerKgK": 880, "emissivity": 0.7, "thicknessM": 0.1}
    one = solve.one_material([wood, concrete])
    assert one["rho"] == pytest.approx(1450.0)
    assert one["k"] == pytest.approx(0.2 / (0.1 / 0.13 + 0.1 / 2.0))
    assert one["cp"] == pytest.approx((50 * 1600 + 240 * 880) / 290)
    assert one["eps"] == 0.9, "the first layer faces out"
    assert solve.one_material([{**wood, "emissivity": None}]) is None, "a material that says too little passes no heat"
    assert solve.one_material([wood, {**concrete, "thicknessM": None}]) is None


def test_cell_zones_list_every_cell_once_in_openfoams_order():
    solve = _solve()
    zone = np.zeros((3, 2, 2), dtype=np.int64)
    zone[2, 1, 1] = 1                                   # the last cell, x fastest: label 2 + 3*1 + 6*1 = 11
    text = solve.cell_zones(zone.ravel(order="F"), ["air", "m1"])
    assert "air\n{\n    type cellZone;\ncellLabels      List<label>\n11\n" in text
    assert "m1\n{\n    type cellZone;\ncellLabels      List<label>\n1\n(\n11\n)" in text


def test_an_element_shows_every_face_cell_next_to_the_heat_and_few_elsewhere():
    solve = _solve()
    wall = np.zeros((40, 3, 10), dtype=bool)
    wall[:, 1, :] = True                         # a wall 40 cells long, one thick
    sparse = solve.cloud_cells(wall, np.zeros_like(wall), 3)
    near = np.zeros_like(wall)
    near[:4] = True                              # the hot frame stands at its end
    dense = solve.cloud_cells(wall, np.zeros_like(wall), 3, near)
    assert len(sparse) < 60, "one point per 3-cell bin"
    assert {tuple(c) for c in np.argwhere(wall & near)} <= {tuple(c) for c in dense}, "every cell by the heat"
    assert len(dense) - len(sparse) < 40 + 1, "and no more"
    far = [c for c in dense if c[0] >= 4]
    assert len(far) == len([c for c in sparse if c[0] >= 4]), "the rest as sparse as before"


def test_fields_are_read_whether_listed_or_uniform(tmp_path):
    solve = _solve()
    (tmp_path / "T").write_text("FoamFile\n{\n}\ninternalField   nonuniform List<scalar> \n3\n(\n293.15\n300\n1173.15\n)\n;\nboundaryField\n{\n}\n")
    (tmp_path / "U").write_text("FoamFile\n{\n}\ninternalField   nonuniform List<vector> \n2\n(\n(0 0 0.5)\n(1e-3 -2 0)\n)\n;\n")
    (tmp_path / "Tu").write_text("FoamFile\n{\n}\ninternalField   uniform 293.15;\n")
    assert solve.read_internal(tmp_path / "T", 3).tolist() == [293.15, 300.0, 1173.15]
    assert solve.read_internal(tmp_path / "U", 2).tolist() == [[0, 0, 0.5], [0.001, -2, 0]]
    assert solve.read_internal(tmp_path / "Tu", 2).tolist() == [293.15, 293.15]


def test_the_case_holds_the_hot_elements_at_their_temperature_and_solves_only_what_has_matter(tmp_path):
    solve = _solve()
    zone = np.zeros((6, 6, 6), dtype=np.int64)
    zone[2:4, 2:4, 0:3] = 1
    zone[2:4, 4, 0:2] = 2
    zone[0, 0, 0] = 3
    props = {"m1": {"name": "pine", "rho": 500, "k": 0.13, "cp": 1600, "eps": 0.9}}
    solve.write_case(tmp_path, shape=(6, 6, 6), origin=np.zeros(3), cell=0.1, zone_of_cell=zone.ravel(order="F"),
                     zone_names=["air", "m1", "hot", "inert"], solids_props=props, hot_k=1173.15, start_k=293.15,
                     ambient_k=263.15, duration=10, frame_s=5, processes=1)
    regions = (tmp_path / "constant" / "regionProperties").read_text(encoding="utf-8")
    assert "fluid (air)" in regions and "solid (m1)" in regions and "hot" not in regions and "inert" not in regions
    air_t = (tmp_path / "0.pending" / "air" / "T").read_text(encoding="utf-8")
    assert "air_to_hot\n    {\n        type            fixedValue;\n        value           uniform 1173.15;" in air_t
    assert "air_to_inert\n    {\n        type            zeroGradient;" in air_t
    assert "inletValue      uniform 263.15;" in air_t, "air comes in at ambient_c"
    wood_t = (tmp_path / "0.pending" / "m1" / "T").read_text(encoding="utf-8")
    assert "m1_to_hot\n    {\n        type            fixedValue;\n        value           uniform 1173.15;" in wood_t
    assert "thermalInertia  true;" in wood_t, "a wood face next to a hot one would jump to thousands of kelvin without it"
    alphat = (tmp_path / "0.pending" / "air" / "alphat").read_text(encoding="utf-8")
    h = solve.h_natural(1173.15 - 263.15)
    assert h == pytest.approx(12.7, abs=0.1), "Nu = 0.1 Ra^(1/3) for 910 K"
    a_hot = solve.wall_alphat(h, 0.1)
    assert 1005.0 * (1.8e-5 / 0.7 + a_hot) / 0.05 == pytest.approx(h), "the wall passes h across the half cell"
    assert f"air_to_hot\n    {{\n        type            fixedValue;\n        value           uniform {solve._g(a_hot)};" in alphat
    a_wall = solve._g(solve.wall_alphat(2.5, 0.1))
    assert f'"air_to_.*"\n    {{\n        type            fixedValue;\n        value           uniform {a_wall};' in alphat
    thermo = (tmp_path / "constant" / "m1" / "thermophysicalProperties").read_text(encoding="utf-8")
    assert "kappa 0.13;" in thermo and "Cp 1600;" in thermo and "rho 500;" in thermo, "the material's own numbers"


# ------------------------------------------------------------------------------ live, with OpenFOAM

@pytest.fixture(scope="module")
def hut(tmp_path_factory) -> Path:
    import os
    import sys
    root = tmp_path_factory.mktemp("air") / "hut"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(HUT, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runner.add_adapter("openfoam.air", root)
    return root


@needs_openfoam
def test_a_hot_post_warms_the_air_above_it_and_the_air_rises(hut, tmp_path, runs):
    model = sim_model.load(hut / "model" / "output.ifc")
    post = next(ref for ref, _gid in model.named.values() if "post" in ref)
    inputs = {"hot": [post], "hot_c": 300, "start_c": 20, "ambient_c": 20, "duration_s": 20, "frame_s": 10,
              "cell_m": 0.2, "margin_m": 0.4, "above_m": 0.6, "processes": 1}
    s = runner.run_scenario(scenario(tmp_path, "post", inputs, solver="openfoam.air"), ifc=hut / "model" / "output.ifc", project=hut)
    folder = Path(s["folder"])
    check_result(folder)
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in record["items"]] == ["air_t", "air_v", "solids", "events"]
    grid = record["grid"]
    first, last = np.load(folder / "air_t" / "00000.npy"), np.load(folder / "air_t" / "00002.npy")
    v = np.load(folder / "air_v" / "00002.npy")
    assert np.nanmax(first) == pytest.approx(20.0, abs=0.01), "the air starts at start_c, at rest"
    # The post stands at x, y 0.9..1.1 m from 0 to 1.2 m. The air over it is warmer than anywhere at the
    # start, and rises.
    cell = grid["cellM"]
    i, j = (int((1.0 - grid["origin"][a]) / cell) for a in (0, 1))
    k = int((1.4 - grid["origin"][2]) / cell)
    assert last[i, j, k] > 21.0, f"the air above the hot post warms ({last[i, j, k]:.1f} °C)"
    assert v[i, j, k, 2] > 0.01, f"and rises ({v[i, j, k, 2]:.3f} m/s up)"
    assert np.all(np.isnan(last[np.isnan(first)])), "a solid cell has no air temperature"
    # The heat the air holds after 20 s, against what natural convection from the post's faces gives at
    # h about 8.6 W/m2K and 280 K. The faces are the grid's: the 0.2 m post takes 2 x 2 x 6 cells of 0.2 m.
    # Plain conduction across the half cell would give a thirtieth of it.
    texts = " ".join(e["text"] for e in s["events"])
    area = float(re.search(r"([0-9.]+) m² of their faces touch the air", texts).group(1))
    assert area == pytest.approx(2.08), "52 faces of the post's 24 cells touch the air"
    rho = 1e5 * 28.96e-3 / 8.314 / (last + 273.15)
    held = np.nansum(rho * 1005.0 * (last - 20.0)) * cell ** 3
    given = 1.31 * 280 ** (1 / 3) * area * 280 * 20
    assert 0.7 * given < held < 1.4 * given, f"the post gives its heat to the air ({held / given:.2f} of h A dT t)"
    owners = json.loads((folder / "solids" / "owners.json").read_text(encoding="utf-8"))
    # A hot element is held, not solved, but it is part of the result at the temperature it is held at: left
    # out, Datum drew it in its own colours (arbirk 2026-12-08: the 900 °C frame looked "textured").
    hot_owner = [n for n, o in enumerate(owners) if "post" in o["ref"]]
    assert len(hot_owner) == 1, "the hot post has points in the solids cloud"
    for f in range(3):
        own, t = (np.load(folder / "solids" / name / f"{f:05d}.npy") for name in ("owner", "t"))
        mine = t[own == hot_owner[0]]
        assert len(mine) and np.allclose(mine, 300.0), f"frame {f}: the post reads 300 °C at every point"
        assert np.all(t[own != hot_owner[0]] < 300.0), "the solved elements stay below it"
    assert "block" in texts and "pass no heat" in texts, "the block of no material is named"
    assert "every property of a solid is the model's" in texts
