"""A room's surface counts what is stacked behind it, and a ceiling is a surface (lite-step #156).

Found by the EnergyPlus adapter on ``examples/08_murermestervilla.py``: the thermal export had no
roofs and no ceilings between storeys. Every ceiling and loft floor of the villa is an
``IfcCovering`` (a board under the joists, batts between them, a deck over them) and the export
read only walls, slabs, roofs, windows and doors; and a wall's core was counted alone, without the
insulated leaf outside it.

Checked by hand on one room, 4 x 3 x 2.5 m, of 200 mm concrete walls and floor:

    roof   12 m2: 13 mm gypsum, and 200 mm mineral wool over it, nothing above:
           U = 1 / (0.10 + 0.013 / l_gypsum + 0.2 / l_wool + 0.04)
    south  10 m2: 200 mm concrete, and outside it a leaf of 190 mm mineral wool, a ventilated
           30 mm cavity and 108 mm brick. EN ISO 6946 counts nothing past a ventilated layer and
           takes the inside surface resistance on its far side:
           U = 1 / (0.13 + 0.2 / l_concrete + 0.19 / l_facade_wool + 0.13)
    floor  a 22 mm board on the slab: the board is the surface, the slab behind it.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lite_step.materials import registry_definition  # noqa: E402
from tools.sim import heat  # noqa: E402
from tools.sim import model as sim_model  # noqa: E402

MODEL = '''
from lite_step import compile_main
from lite_step.models import Project, Wall, Slab, Space, Element, Box, Point, Material, LayerSet

T, H, LX, LY = 200, 2500, 4000, 3000
CONCRETE = Material(key="Concrete_C25-30")


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(Box(name="body", start=Point(x=x0, y=y0, z=0), end=Point(x=x1, y=y1, z=H), material=CONCRETE))
    return w


def covering(name, kind, z0, z1, key):
    c = Element(ifc_class="IfcCovering", predefined_type=kind, name=name)
    c.add(Box(start=Point(x=-T, y=-T, z=z0), end=Point(x=LX + T, y=LY + T, z=z1), material=Material(key=key)))
    return c


def generate_project():
    proj = Project(name="Build-up")
    leaf = Wall(name="leaf")
    leaf.add(Box(name="body", start=Point(x=-T, y=-T - 328, z=0), end=Point(x=LX + T, y=-T, z=H)))
    leaf.layers = LayerSet(name="sandwich", outward=(0, -1, 0),
                           layers=[Material(key="Brick_Red_DK", thickness_mm=108),
                                   Material(key="Cavity_Ventilated", thickness_mm=30),
                                   Material(key="MineralWool_Facade34", thickness_mm=190)])
    floor = Slab(name="floor")
    floor.add(Box(name="body", start=Point(x=-T, y=-T, z=-222), end=Point(x=LX + T, y=LY + T, z=-22), material=CONCRETE))
    room = Space(name="room")
    room.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=LX, y=LY, z=H)))
    proj.add(wall("south", -T, -T, LX + T, 0), leaf, wall("north", -T, LY, LX + T, LY + T),
             wall("west", -T, 0, 0, LY), wall("east", LX, 0, LX + T, LY), floor,
             covering("board", "FLOORING", -22, 0, "Chipboard_P6"),
             covering("ceiling", "CEILING", H, H + 13, "Gypsum_Standard"),
             covering("batts", "INSULATION", H + 13, H + 213, "MineralWool_Acoustic37"), room)
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
'''


def _conductivity(key: str) -> float:
    return float(registry_definition(key).psets["Pset_MaterialThermal"]["ThermalConductivity"])


@pytest.fixture(scope="module")
def room(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("buildup")
    (root / "output.py").write_text(MODEL, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    thermal = heat.export(sim_model.load(root / "output.ifc", cache_dir=root / "cache"))
    assert thermal["thermal"] == "1.5"
    (zone,) = thermal["zones"]
    return {s["ref"]: s for s in zone["surfaces"]}


def test_a_ceiling_covering_is_the_room_s_roof_with_the_insulation_over_it(room):
    roof = room["covering:ceiling"]
    assert (roof["kind"], roof["to"]) == ("roof", "outside")
    assert roof["areaM2"] == pytest.approx(12.0, abs=1e-3)
    by_hand = 1 / (0.10 + 0.013 / _conductivity("Gypsum_Standard") + 0.2 / _conductivity("MineralWool_Acoustic37") + 0.04)
    assert roof["uWPerM2K"] == pytest.approx(by_hand, rel=1e-4)
    assert "covering:batts" not in room, "the batts are behind the ceiling, not a surface of the room"


def test_a_wall_counts_the_leaf_outside_it_up_to_the_ventilated_cavity(room):
    south = room["wall:south"]
    by_hand = 1 / (0.13 + 0.2 / _conductivity("Concrete_C25-30") + 0.19 / _conductivity("MineralWool_Facade34") + 0.13)
    assert south["uWPerM2K"] == pytest.approx(by_hand, rel=1e-4)
    assert "up to a ventilated layer" in south["uFrom"] and "wall:leaf" in south["uFrom"]
    assert room["wall:north"]["uWPerM2K"] == pytest.approx(1 / (0.13 + 0.2 / _conductivity("Concrete_C25-30") + 0.04), rel=1e-4), \
        "a wall with nothing behind it is itself alone"


def test_the_nearer_of_two_elements_on_a_face_is_the_surface_and_the_other_is_behind_it(room):
    floor = room["covering:board"]
    assert (floor["kind"], floor["to"]) == ("floor", "ground")
    assert floor["areaM2"] == pytest.approx(12.0, abs=1e-3)
    assert "slab:floor" not in room, "the slab under the board is not counted a second time"
    by_hand = 1 / (0.17 + 0.022 / _conductivity("Chipboard_P6") + 0.2 / _conductivity("Concrete_C25-30") + 0.0)
    assert floor["uWPerM2K"] == pytest.approx(by_hand, rel=1e-4)
