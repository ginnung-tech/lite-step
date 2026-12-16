"""A fire on an element: the ``materials`` export and the ``fds.fire`` adapter (contract ``sim-solver`` 1.12).

Every property of matter a fire run reads comes from the model: lite-step's material library states it
(``lite_step/materials/dk.py``), the compiler writes it into the IFC's material property sets, the
``materials`` export reads it back, and the adapter writes FDS' ``MATL`` and ``REAC`` from it. Nothing is
filled in on the way.

Without FDS on this computer the live tests skip, saying so; the rest checks the export, how the adapter
turns voxels into solids, and its solver record.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lite_step.tests.test_tools_sim import REPO, runs, scenario, two_rooms  # noqa: F401  (fixtures)
from tools.sim import envs, runner
from tools.sim import model as sim_model
from tools.sim.records import check_result, check_solver

ADAPTER = REPO / "tools" / "sim" / "adapters" / "fds.fire"


def _solve():
    spec = importlib.util.spec_from_file_location("fds_fire_solve", ADAPTER / "solve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fds() -> str:
    """Why the live tests cannot run here, or "" when FDS is found as the runner finds it."""
    entry = json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))["requires"][0]
    try:
        envs.find_program(entry, 0)
    except Exception as e:  # noqa: BLE001  (the reason is the skip's text)
        return f"FDS is not found (on PATH, or LITE_STEP_PROGRAM_FDS): {e}"
    return ""


needs_fds = pytest.mark.skipif(bool(_fds()), reason=_fds() or "FDS found")


# ------------------------------------------------------------------------------ the material library

def test_solid_wood_states_how_it_burns_and_radiates_with_its_source():
    from lite_step.materials.dk import MATERIALS

    for key in ("Timber_C24", "Glulam_GL24h", "Glulam_GL28h", "Timber_Log_Pine"):
        psets = MATERIALS[key].psets
        assert psets["Pset_MaterialOptical"]["ThermalIrEmissivityFront"] == 0.9, key
        burning = psets["DK_Burning"]
        assert (burning["FuelFormula"], burning["EffectiveHeatOfCombustion"], burning["SootYield"], burning["COYield"]) == \
            ("CH1.7O0.74N0.002", 14.5e6, 0.015, 0.004), key
        assert "NIST SP 1019" in burning["DataSource"] and "SFPE" in burning["DataSource"], "every number names where it came from"
    assert "DK_Burning" not in MATERIALS["Concrete_C25-30"].psets, "concrete does not burn; nothing says it does"
    assert "DK_Burning" not in MATERIALS["Glass_Monolithic"].psets


# ------------------------------------------------------------------------------ the export

@pytest.fixture(scope="module")
def two_rooms_read(two_rooms):
    return sim_model.load(two_rooms / "model" / "output.ifc")


def test_the_materials_export_reads_each_number_from_the_ifc_and_fills_in_none(two_rooms_read, tmp_path):
    written = sim_model.write_exports(two_rooms_read, [{"export": "materials"}], tmp_path)
    assert written == ["materials.json"]
    doc = json.loads((tmp_path / "materials.json").read_text(encoding="utf-8"))
    assert doc["materials"] == "1.0"
    by_name = {m["name"]: m for item in doc["items"] for m in item["materials"]}
    frame, glass, concrete = by_name["Timber_C24"], by_name["Glass_Monolithic"], by_name["Concrete_C25-30"]
    assert (frame["densityKgPerM3"], frame["conductivityWPerMK"], frame["specificHeatJPerKgK"], frame["emissivity"]) == (420.0, 0.12, 1600.0, 0.9)
    assert frame["burning"] == {"fuelFormula": "CH1.7O0.74N0.002", "heatOfCombustionJPerKg": 14.5e6, "charYield": 0.18,
                                "sootYield": 0.015, "coYield": 0.004}
    assert (glass["conductivityWPerMK"], glass["emissivity"], glass["burning"]) == (1.0, 0.837, None), \
        "glass states its emissivity in the library (EN 673, Pset_MaterialOptical) and nothing that burns"
    assert (concrete["densityKgPerM3"], concrete["conductivityWPerMK"], concrete["burning"]) == (2400.0, 2.0, None)
    assert all(m["thicknessM"] is None for m in by_name.values()), "none of these is a layer set"


def test_a_need_that_names_property_sets_gets_them_as_the_ifc_states_them(two_rooms_read, tmp_path):
    sim_model.write_exports(two_rooms_read, [{"export": "materials", "psets": ["Pset_MaterialWood", "Pset_Nowhere"]}], tmp_path)
    by_name = {m["name"]: m for item in json.loads((tmp_path / "materials.json").read_text(encoding="utf-8"))["items"]
               for m in item["materials"]}
    assert by_name["Timber_C24"]["psets"] == {"Pset_MaterialWood": {"Species": "Spruce/Pine", "StrengthGrade": "C24", "MoistureContent": 12}}
    assert by_name["Concrete_C25-30"]["psets"] == {}, "a set the material does not have is left out, never made up"
    sim_model.write_exports(two_rooms_read, [{"export": "materials"}], tmp_path)
    plain = json.loads((tmp_path / "materials.json").read_text(encoding="utf-8"))
    assert all("psets" not in m and "_psets" not in m for item in plain["items"] for m in item["materials"])


def test_the_materials_export_lists_the_voxels_owners_in_their_order(two_rooms_read, tmp_path):
    sim_model.write_exports(two_rooms_read, [{"export": "voxels", "cellM": 0.25, "owners": True}, {"export": "materials"}], tmp_path)
    owners = json.loads((tmp_path / "voxels.json").read_text(encoding="utf-8"))["elements"]
    items = json.loads((tmp_path / "materials.json").read_text(encoding="utf-8"))["items"]
    assert [(e["ref"], e["globalId"]) for e in owners] == [(i["ref"], i["globalId"]) for i in items]
    assert len(items) > 10


def test_a_read_model_keeps_its_materials_in_the_cache(two_rooms, tmp_path):
    first = sim_model.load(two_rooms / "model" / "output.ifc", cache_dir=tmp_path)
    again = sim_model.load(two_rooms / "model" / "output.ifc", cache_dir=tmp_path)
    assert first.materials and again.materials == first.materials


# ------------------------------------------------------------------------------ the adapter, without FDS

def test_the_solver_record_is_valid_and_reads_the_model_it_needs():
    record = json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))
    check_solver(record)
    assert record["needs"] == [{"export": "voxels", "owners": True, "cellM": {"from": "inputs.cell_m"}},
                               {"export": "materials"}, {"export": "spaces"}]
    assert record["source"] == "project" and record["requires"][0]["program"] == "fds"


def test_a_shell_is_filled_to_a_solid_and_a_room_stays_air():
    solve = _solve()
    surface = np.zeros((12, 12, 8), dtype=np.uint8)
    owners = np.zeros(surface.shape, dtype=np.int64)
    # A wall three cells thick of which the voxels give only its two faces (and its ends), owner 1;
    # a hollow ring of walls around a room in the middle, owner 2.
    surface[2:10, 2, 1:6] = surface[2:10, 4, 1:6] = 1
    surface[2, 2:5, 1:6] = surface[9, 2:5, 1:6] = 1
    surface[2:10, 2:5, 1] = surface[2:10, 2:5, 5] = 1
    owners[surface == 1] = 1
    surface[3:9, 6, 1:6] = surface[3:9, 10, 1:6] = surface[3, 6:11, 1:6] = surface[8, 6:11, 1:6] = 1
    surface[3:9, 6:11, 6] = 1
    owners[3:9, 6:11, 1:7][surface[3:9, 6:11, 1:7] == 1] = 2
    room = (np.array([4, 7, 1]), np.array([8, 10, 6]))
    solid, whose = solve.solids(surface, owners, [room])
    assert solid[5, 3, 3] and whose[5, 3, 3] == 1, "the inside of the wall is solid, and the wall's"
    assert not solid[5, 8, 3], "the room's air is air"
    assert not solid[0, 0, 0] and not solid[11, 11, 7], "the air outside is air"
    for (o, i0, i1, j0, j1, k0, k1) in solve.boxes(whose):
        assert (whose[i0:i1, j0:j1, k0:k1] == o).all()
    covered = sum((i1 - i0) * (j1 - j0) * (k1 - k0) for (_o, i0, i1, j0, j1, k0, k1) in solve.boxes(whose))
    assert covered == int((whose > 0).sum()), "the boxes cover every solid cell once"


def test_an_elements_thickness_is_its_cells_across_not_twice_its_depth():
    # A window frame one cell thick is one cell thick. A distance transform calls it two, which put its
    # "halfway in" sample on the far face and doubled the depth FDS conducts through.
    solve = _solve()
    whose = np.zeros((10, 10, 10), dtype=np.int32)
    whose[2:8, 4, 1:9] = 1      # a plate one cell thick
    whose[1:9, 6:9, 1:9] = 2    # a slab three cells thick, touching the plate's neighbour cells only through air
    whose[0, 0, 0] = 3          # a lone cell
    thick = solve.element_thicknesses(whose, 0.1)
    assert thick == pytest.approx({1: 0.1, 2: 0.3, 3: 0.1})


def test_the_burners_faces_are_those_that_see_air():
    solve = _solve()
    solid = np.zeros((5, 5, 5), dtype=bool)
    solid[2, 2, 1:4] = True       # a post three cells tall
    solid[:, :, 0] = True         # on a floor
    post = np.zeros_like(solid)
    post[2, 2, 1:4] = True
    faces = solve.faces_to_air(solid, post)
    assert {ior: len(c) for c, ior in faces} == {1: 3, -1: 3, 2: 3, -2: 3, 3: 1, -3: 0}, "four sides and the top; the floor hides its foot"


def test_moss_between_two_logs_is_shown_at_the_logs_faces_next_to_it():
    # At 0.1 m a strip of moss between two logs touches no air. It must still be pictured (Datum leaves an
    # owner with no points textured), at the nearest faces of what covers it, and say how far it reached.
    solve = _solve()
    solid = np.zeros((7, 7, 7), dtype=bool)
    solid[1:6, 2:5, 1:6] = True        # two logs and the moss, one block
    moss = np.zeros_like(solid)
    moss[1:6, 3, 3] = True             # the moss, wholly inside
    moss[1, 3, 3] = moss[5, 3, 3] = False
    faces, grown = solve.covered_faces(solid, moss)
    assert grown == 1, "one cell out, the logs' faces"
    assert sum(len(c) for c, _ior in faces) > 0
    own, n0 = solve.covered_faces(solid, solid)
    assert n0 == 0, "an element that sees air keeps its own faces"
    assert sum(len(c) for c, _ior in own) == sum(len(c) for c, _ior in solve.faces_to_air(solid, solid))


def test_a_room_with_no_roof_is_open_and_a_closed_one_is_not():
    solve = _solve()
    surface = np.zeros((10, 10, 8), dtype=np.uint8)
    surface[2:8, 2, 1:6] = surface[2:8, 7, 1:6] = surface[2, 2:8, 1:6] = surface[7, 2:8, 1:6] = 1
    surface[2:8, 2:8, 1] = 1
    room = (np.array([3, 3, 2]), np.array([7, 7, 5]))
    assert solve.open_rooms(surface, [room]) == [True], "no roof: the room's air is the outside's"
    surface[2:8, 2:8, 5] = 1
    assert solve.open_rooms(surface, [room]) == [False], "a roof closes it"
    surface[4, 2, 3] = 0
    assert solve.open_rooms(surface, [room]) == [True], "one hole in a wall opens it again"


def test_a_fuel_of_more_than_carbon_hydrogen_oxygen_and_nitrogen_is_refused():
    solve = _solve()
    assert solve.formula_atoms("CH1.7O0.74N0.002") == {"C": 1.0, "H": 1.7, "O": 0.74, "N": 0.002}
    with pytest.raises(solve.Refused, match="Cl"):
        solve.formula_atoms("C2H3Cl")
    assert [solve.nice(n) for n in (7, 79, 97, 128)] == [8, 80, 100, 128]


# ------------------------------------------------------------------------------ live, with FDS

HUT = """
from lite_step import compile_main
from lite_step.models import Project, Wall, Slab, Space, Element, Box, Point, Material

LOG, POST, STONE = Material(key="Timber_Log_Pine"), Material(key="Timber_C24"), Material(key="Concrete_C25-30")
T, H, L = 200, 2000, 2000


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(Box(name="logs", start=Point(x=x0, y=y0, z=0), end=Point(x=x1, y=y1, z=H), material=LOG))
    return w


def generate_project():
    proj = Project(name="Hut")
    floor, lid = Slab(name="floor"), Slab(name="lid")
    floor.add(Box(name="body", start=Point(x=-T, y=-T, z=-T), end=Point(x=L + T, y=L + T, z=0), material=STONE))
    lid.add(Box(name="body", start=Point(x=-T, y=-T, z=H), end=Point(x=L + T, y=L + T, z=H + T), material=LOG))
    post = Element(name="post", ifc_class="IfcMember")
    post.add(Box(name="wood", start=Point(x=900, y=900, z=0), end=Point(x=1100, y=1100, z=1200), material=POST))
    block = Element(name="block", ifc_class="IfcBuildingElementProxy")
    block.add(Box(name="stuff", start=Point(x=200, y=200, z=0), end=Point(x=600, y=600, z=400)))
    hut = Space(name="hut")
    hut.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=L, y=L, z=H)))
    proj.add(wall("south", -T, -T, L + T, 0), wall("north", -T, L, L + T, L + T), wall("west", -T, 0, 0, L),
             wall("east", L, 0, L + T, L), floor, lid, post, block, hut)
    return proj


result = generate_project()
"""


@pytest.fixture(scope="module")
def hut(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("fire") / "hut"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(HUT, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runner.add_adapter("fds.fire", root)
    return root


def _post_ref(hut: Path) -> str:
    model = sim_model.load(hut / "model" / "output.ifc")
    return next(ref for ref, _gid in model.named.values() if "post" in ref)


@needs_fds
def test_a_burning_post_heats_its_hut_at_the_heat_release_asked_for(hut, tmp_path, runs):
    inputs = {"burning": [_post_ref(hut)], "peak_kw": 60, "growth_s": 30, "duration_s": 12, "frame_s": 4,
              "outside_c": -10, "inside_c": 20, "cell_m": 0.2, "processes": 1}
    s = runner.run_scenario(scenario(tmp_path, "post", inputs, solver="fds.fire"), ifc=hut / "model" / "output.ifc", project=hut)
    folder = Path(s["folder"])
    check_result(folder)
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in record["items"]] == ["fire", "hrr", "events"]
    hrr = json.loads((folder / "hrr.json").read_text(encoding="utf-8"))["series"][0]["v"]
    # t-squared to 1 MW in 30 s reaches 60 kW at 7.3 s: by 12 s the burner gives its peak.
    assert hrr[-1] == pytest.approx(60_000, rel=0.15), f"FDS releases {hrr[-1]:.0f} W at the end, the burner asks 60 kW"
    owners = json.loads((folder / "fire" / "owners.json").read_text(encoding="utf-8"))
    post = next(n for n, o in enumerate(owners) if "post" in o["ref"])
    first, last = (np.load(folder / "fire" / v / f"{f:05d}.npy") for v, f in (("t", 0), ("t", 3)))
    own = np.load(folder / "fire" / "owner" / "00000.npy")
    # A burning element has points on its faces only, each at the flame on it (gas, coarse at 0.2 m: about
    # 100 °C here). No point halfway in: FDS keeps a burner's inside cool, and Datum would grade the face
    # paler with it, so no point on the post may read as the cold wood.
    flame = last[own == post]
    assert float(flame.max()) > 80.0, f"the burning post's faces show the flame on them ({flame.max():.0f} °C)"
    assert float(flame.min()) > inputs["inside_c"] + 20, f"no point on the burning post is its cold wood ({flame.min():.0f} °C)"
    hut_room = next(n for n, o in enumerate(owners) if o["in"] == "space")
    assert float(first[own == hut_room].max()) == pytest.approx(20.0, abs=0.5), "the hut's air starts at inside_c"
    assert float(last[own == hut_room].max()) > 60.0, "60 kW in 8 m3 heats the air under the lid"
    walls = [n for n, o in enumerate(owners) if o["ref"].startswith("wall:")]
    assert walls and float(first[np.isin(own, walls)].max()) == pytest.approx(5.0, abs=0.01), "solids start between inside and outside"
    texts = " ".join(e["text"] for e in s["events"])
    assert "block" in texts and "ADIABATIC" in texts, "the block of no material passes no heat, and the result says so by name"
    assert "every property of matter is the model's" in texts


@needs_fds
def test_an_element_whose_material_does_not_say_how_it_burns_is_refused_by_name(hut, tmp_path, runs):
    model = sim_model.load(hut / "model" / "output.ifc")
    floor = next(ref for ref, _gid in model.named.values() if "floor" in ref)
    from tools.sim.records import SimError
    with pytest.raises(SimError, match="DK_Burning"):
        runner.run_scenario(scenario(tmp_path, "stone", {"burning": [floor], "duration_s": 10, "cell_m": 0.2, "processes": 1},
                                     solver="fds.fire"), ifc=hut / "model" / "output.ifc", project=hut)
